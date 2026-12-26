from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
import os
import re
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

from cat import Embeddings

from .constants import DISPLAY_FORMULA, INLINE_FORMULA, LATEX_ENV

# Clustering builds an N x N cosine-similarity matrix (and the math-aware
# chunker keeps a full copy), so memory grows O(N^2): a huge document with
# tens of thousands of source chunks needs tens of GB and OOMs the host.
# Bound each clustering window to this many elements; windows are processed
# sequentially and concatenated in order, so small inputs (<= limit) keep the
# exact single-window path as before.
_DEFAULT_MAX_CLUSTER_ELEMENTS = 1024


def _env_max_cluster_elements() -> int:
    raw = os.environ.get("CAT_SEMANTIC_CHUNKER_MAX_CLUSTER_ELEMENTS", "").strip()
    if not raw:
        return _DEFAULT_MAX_CLUSTER_ELEMENTS
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MAX_CLUSTER_ELEMENTS
    return value if value > 0 else _DEFAULT_MAX_CLUSTER_ELEMENTS


MAX_CLUSTER_ELEMENTS = _env_max_cluster_elements()


class BaseSemanticChunker(ABC):
    def __init__(self, max_tokens: int, cluster_threshold: float, similarity_threshold: float):
        self.device = (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
        self.max_tokens = max_tokens
        self.cluster_threshold = cluster_threshold
        self.similarity_threshold = similarity_threshold
        self._embedder: Optional[Embeddings] = None

    @property
    def embedder(self):
        return self._embedder

    @embedder.setter
    def embedder(self, embedder: Embeddings):
        self._embedder = embedder

    def _token_budget(self) -> int:
        """Chunk token budget: the configured max_tokens, capped by the embedder's
        max_input_tokens when declared.

        ``max_tokens`` is the target chunk size; ``max_input_tokens`` is the
        embedder's hard input ceiling. The budget is the smaller of the two (with
        a small headroom on the embedder side for batching/tokenizer
        overestimation), so merged chunks respect the configured size and never
        exceed the embedder; the core rabbit-hole also re-checks the final list
        against embedder.max_input_tokens as an extra guard.
        """
        embedder_budget = getattr(self._embedder, "max_input_tokens", None)
        if embedder_budget and embedder_budget > 0:
            # leave small headroom for batching/tokenizer overestimation
            ceiling = max(1, int(embedder_budget * 0.9))
            if self.max_tokens and self.max_tokens > 0:
                return min(self.max_tokens, ceiling)
            return ceiling
        return self.max_tokens

    def _count_tokens(self, text: str) -> int:
        """Count tokens for a chunk, preferring the embedder's own estimator so
        the count matches the model that will embed it."""
        if self._embedder is not None and hasattr(self._embedder, "_estimate_tokens"):
            return self._embedder._estimate_tokens(text)
        # fallback: conservative ~3 chars/token, never an undercount
        return max(1, len(text) // 3)

    def _atomic_spans(self, text: str) -> List[Tuple[int, int]]:
        """Spans that budget splitting must keep whole (none by default)."""
        return []

    def _split_text_to_budget(
        self,
        text: str,
        budget: int,
        atomic_spans: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Tuple[str, bool]]:
        """Split *text* into pieces within *budget* tokens.

        Spans in *atomic_spans* (e.g. formulas) are kept whole. A single atomic
        span that alone exceeds *budget* is emitted as its own piece and flagged
        ``True`` so callers can record it instead of looping or dropping text.
        """
        if not text or budget <= 0 or self._count_tokens(text) <= budget:
            return [(text, False)]

        units: List[Tuple[str, bool]] = []
        pos = 0
        for start, end in sorted(atomic_spans or []):
            if start < pos:
                continue
            if start > pos:
                units.extend((word, False) for word in text[pos:start].split())
            units.append((text[start:end], True))
            pos = end
        if pos < len(text):
            units.extend((word, False) for word in text[pos:].split())

        pieces: List[Tuple[str, bool]] = []
        i = 0
        n = len(units)
        while i < n:
            unit_text, is_atomic = units[i]
            if self._count_tokens(unit_text) > budget:
                pieces.append((unit_text, is_atomic))
                i += 1
                continue
            lo, hi = i + 1, n
            while lo < hi:
                mid = (lo + hi + 1) // 2
                candidate = " ".join(unit for unit, _ in units[i:mid])
                if self._count_tokens(candidate) <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            pieces.append((" ".join(unit for unit, _ in units[i:lo]), False))
            i = lo
        return pieces

    def _fit_to_embed_budget(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pre-split any chunk whose text is too large for the embedder.

        The clustering step embeds every chunk; if one chunk alone exceeds the
        embedder's input window the request fails. We therefore split oversized
        chunks into budget-sized sub-chunks HERE, before any embedding, so the
        full text is always chunked before it is ever sent to the embedder.
        Sub-chunks inherit the metadata; the downstream merge step re-joins them
        (and applies ``_token_budget``) so the final output size is unaffected.
        """
        budget = self._token_budget()
        if budget <= 0:
            return chunks

        fitted: List[Dict[str, Any]] = []
        for chunk in chunks:
            text = chunk.get("text", "")
            if not text or self._count_tokens(text) <= budget:
                fitted.append(chunk)
                continue
            for piece, _oversized in self._split_text_to_budget(
                text, budget, self._atomic_spans(text)
            ):
                fitted.append({**chunk, "text": piece})
        return fitted

    def _calculate_clusters(self, adjusted: np.ndarray, n: int) -> List:
        def find(x: int):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int):
            parent[find(x)] = find(y)

        parent = list(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if adjusted[i, j] >= self.cluster_threshold:
                    union(i, j)

        clusters = [find(i) for i in range(n)]
        cluster_map = {cid: k for k, cid in enumerate(sorted(set(clusters)))}
        return [cluster_map[c] for c in clusters]

    def chunk(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        # Always chunk the full text before any embedding: split oversized
        # chunks into embed-budget-sized sub-chunks here, so the clustering
        # embed (which runs on the whole input list) never sees text that
        # exceeds the embedder's input window.
        chunks = self._fit_to_embed_budget(chunks)

        # Clustering builds an N x N cosine-similarity matrix (plus a full copy
        # in the math-aware chunker), so memory grows O(N^2) and a huge document
        # (tens of thousands of source chunks) would need tens of GB. Cluster in
        # sequential windows of at most MAX_CLUSTER_ELEMENTS elements and
        # concatenate the results in order; inputs within the limit take the
        # exact same single-window path as before.
        window = MAX_CLUSTER_ELEMENTS
        if window <= 0 or len(chunks) <= window:
            return self._chunk(chunks)

        result: List[Dict[str, Any]] = []
        for start in range(0, len(chunks), window):
            result.extend(self._chunk(chunks[start:start + window]))
        return result

    @abstractmethod
    def _chunk(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pass


class SemanticChunker(BaseSemanticChunker):
    def _chunk(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # calculate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = np.array(self.embedder.embed_documents(texts))

        # compute similarity
        similarity_matrix = np.zeros((0, 0)) if embeddings.size == 0 else cosine_similarity(embeddings)

        # calculate clusters
        clusters = self._calculate_clusters(similarity_matrix, similarity_matrix.shape[0])

        # merge chunks
        if not chunks or not clusters:
            return []

        cluster_map = defaultdict(list)
        for idx, cluster_id in enumerate(clusters):
            cluster_map[cluster_id].append(chunks[idx])

        merged_chunks = []
        for chunk_list in cluster_map.values():
            current_text = ""
            current_meta = []

            for chunk in chunk_list:
                next_text = (current_text + " " + chunk["text"]).strip()
                num_tokens = self._count_tokens(next_text)

                if current_text and num_tokens > self._token_budget():
                    merged_chunks.append({
                        "text": current_text,
                        "metadata": current_meta
                    })
                    current_text = chunk["text"]
                    current_meta = [chunk]
                else:
                    current_text = next_text
                    current_meta.append(chunk)

            if current_text:
                merged_chunks.append({
                    "text": current_text,
                    "metadata": current_meta
                })

        return merged_chunks


class MathAwareSemanticChunker(BaseSemanticChunker):
    """
    Math-aware semantic chunker that combines the semantic clustering approach
    of SemanticChunker with formula-awareness inspired by MathAwareHierarchicalChunker.

    Key behaviours:
    1. Formulas (display ``$$…$$``, LaTeX environments, inline ``$…$``) are replaced
       with unique placeholders *before* embeddings are computed, so semantic similarity
       is driven by the surrounding prose rather than raw formula symbols.
    2. Adjacent chunk pairs where at least one carries a formula receive a configurable
       similarity boost (``formula_context_boost``) so they tend to cluster together and
       the formula is never left without its explanatory context.
    3. After the union-find merge step, placeholders are restored to their original
       formula strings and each output chunk is annotated with ``has_formula`` and
       ``formula_count`` metadata fields.
    """
    def __init__(
        self,
        max_tokens: int,
        cluster_threshold: float,
        similarity_threshold: float,
        formula_context_boost: float = 0.3,
    ):
        super().__init__(max_tokens, cluster_threshold, similarity_threshold)
        self.formula_context_boost = formula_context_boost

    @staticmethod
    def _protect_formulas(text: str, chunk_index: int = 0) -> Tuple[str, Dict[str, str]]:
        """
        Replace every formula in *text* with a unique placeholder.
        Placeholders encode the chunk index so they never collide across chunks.
        Returns ``(protected_text, formula_map)`` where ``formula_map`` maps each
        placeholder back to the original formula string.
        """
        formula_map: Dict[str, str] = {}
        protected = text
        counter = 0

        # Order matters: display > LaTeX env > inline (avoids partial matches)
        patterns = [
            (DISPLAY_FORMULA, re.DOTALL),
            (LATEX_ENV, re.DOTALL),
            (INLINE_FORMULA, 0),
        ]
        for pattern, flags in patterns:
            for match in re.finditer(pattern, text, flags):
                formula = match.group(0)
                placeholder = f"__FORMULA_{chunk_index}_{counter}__"
                formula_map[placeholder] = formula
                protected = protected.replace(formula, placeholder, 1)
                counter += 1

        return protected, formula_map

    @staticmethod
    def _restore_formulas(text: str, formula_map: Dict[str, str]) -> str:
        """Substitute all placeholders back with their original formula strings."""
        restored = text
        for placeholder, formula in formula_map.items():
            restored = restored.replace(placeholder, formula)
        return restored

    @staticmethod
    def _formula_spans(text: str) -> List[Tuple[int, int]]:
        """Return non-overlapping ``(start, end)`` spans of formulas in *text*."""
        spans: List[Tuple[int, int]] = []
        patterns = [
            (DISPLAY_FORMULA, re.DOTALL),
            (LATEX_ENV, re.DOTALL),
            (INLINE_FORMULA, 0),
        ]
        for pattern, flags in patterns:
            for match in re.finditer(pattern, text, flags):
                start, end = match.span()
                overlaps = any(
                    start < existing_end and existing_start < end
                    for existing_start, existing_end in spans
                )
                if overlaps:
                    continue
                spans.append((start, end))
        spans.sort()
        return spans

    def _atomic_spans(self, text: str) -> List[Tuple[int, int]]:
        return self._formula_spans(text)

    def _chunk(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        def _flush() -> None:
            restored = self._restore_formulas(current_text, current_fmap)
            formula_cnt = len(current_fmap)
            for piece, oversized_formula in self._split_text_to_budget(
                restored, self._token_budget(), self._formula_spans(restored)
            ):
                entry = {
                    "text": piece,
                    "metadata": current_meta,
                    "has_formula": formula_cnt > 0,
                    "formula_count": formula_cnt,
                }
                if oversized_formula:
                    entry["oversized_formula"] = True
                merged_chunks.append(entry)

        # ---- Step 1: protect formulas per chunk with unique placeholders
        formula_maps: List[Dict[str, str]] = []
        protected_chunks: List[Dict[str, Any]] = []
        restored_texts: List[str] = []

        for idx, chunk in enumerate(chunks):
            p_text, f_map = self._protect_formulas(chunk["text"], chunk_index=idx)
            formula_maps.append(f_map)
            protected_chunks.append({**chunk, "text": p_text})
            restored_texts.append(self._restore_formulas(p_text, f_map))

        # ---- Step 2: compute embeddings on formula-protected text
        texts = [c["text"] for c in protected_chunks]
        embeddings = np.array(self.embedder.embed_documents(texts))

        # ---- Step 3: cosine similarity + formula-context boost
        n = len(protected_chunks)
        similarity_matrix = cosine_similarity(embeddings)

        has_formula_flags = [bool(fm) for fm in formula_maps]

        adjusted = similarity_matrix.copy()
        for i in range(n):
            for j in range(i + 1, n):
                # Boost similarity between *adjacent* chunks when either has a formula
                if (has_formula_flags[i] or has_formula_flags[j]) and abs(i - j) == 1:
                    boosted = adjusted[i, j] + self.formula_context_boost
                    adjusted[i, j] = min(boosted, 1.0)
                    adjusted[j, i] = adjusted[i, j]

        # ---- Step 4: union-find clustering
        cluster_ids = self._calculate_clusters(adjusted, n)

        # ---- Step 5: group by cluster (preserving original order)
        cluster_groups: Dict[int, List[Tuple[int, Dict[str, Any], Dict[str, str]]]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            cluster_groups[cid].append((idx, protected_chunks[idx], formula_maps[idx]))

        # ---- Step 6: merge within each cluster, then restore formulas
        merged_chunks: List[Dict[str, Any]] = []

        for group in cluster_groups.values():
            current_text: str = ""
            current_restored: str = ""
            current_meta: List[Any] = []
            current_fmap: Dict[str, str] = {}

            for idx, chunk, f_map in group:
                next_text = (current_text + " " + chunk["text"]).strip()
                next_restored = (current_restored + " " + restored_texts[idx]).strip()
                merged_fmap = {**current_fmap, **f_map}
                over_budget = (
                    self._count_tokens(next_text) > self._token_budget()
                    or self._count_tokens(next_restored) > self._token_budget()
                )

                if current_text and over_budget:
                    _flush()
                    current_text = chunk["text"]
                    current_restored = restored_texts[idx]
                    current_meta = [chunk]
                    current_fmap = dict(f_map)
                else:
                    current_text = next_text
                    current_restored = next_restored
                    current_meta.append(chunk)
                    current_fmap = merged_fmap

            if current_text:
                _flush()

        return merged_chunks
