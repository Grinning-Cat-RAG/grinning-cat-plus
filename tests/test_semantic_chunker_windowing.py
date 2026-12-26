"""Bounded clustering windows in ``BaseSemanticChunker.chunk``.

Clustering builds an N x N cosine-similarity matrix (plus a full copy in the
math-aware chunker), so memory grows O(N^2). A huge document with tens of
thousands of source chunks therefore needs tens of GB and OOMs the host. The
chunker must cluster in sequential windows of at most ``MAX_CLUSTER_ELEMENTS``
elements, concatenating the per-window results in order; inputs within the
limit keep the exact single-window path as before.
"""
from __future__ import annotations

import importlib
import sys
import types

import pytest


@pytest.fixture(scope="module")
def semantic_chunker():
    cat = types.ModuleType("cat")
    setattr(cat, "Embeddings", object)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "cat", cat)
        module = importlib.import_module("grinning_cat_plus.chunkers.semantic_chunker")
        yield module
        _ = sys.modules.pop("grinning_cat_plus.chunkers.semantic_chunker", None)


class SpyEmbedder:
    """Deterministic embedder that records the size of every ``embed_documents`` call.

    Vectors alternate between two orthogonal directions so clustering splits the
    input into two clusters (non-trivial merge order) without any network.
    """

    def __init__(self, max_input_tokens: int | None = 100):
        self.max_input_tokens = max_input_tokens
        self.calls: list[list[str]] = []

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [
            [1.0, 0.0, 0.0] if i % 2 == 0 else [0.0, 1.0, 0.0]
            for i in range(len(texts))
        ]


def _chunker(module, kind: str, embedder: SpyEmbedder):
    if kind == "semantic":
        chunker = module.SemanticChunker(
            max_tokens=10_000,
            cluster_threshold=0.5,
            similarity_threshold=0.5,
        )
    else:
        chunker = module.MathAwareSemanticChunker(
            max_tokens=10_000,
            cluster_threshold=0.5,
            similarity_threshold=0.5,
            formula_context_boost=0.3,
        )
    chunker.embedder = embedder
    return chunker


def _chunks(n: int):
    return [
        {"text": f"w{i}", "metadata": [{"page_number": i + 1}]}
        for i in range(n)
    ]


def test_max_cluster_elements_constant_exists(semantic_chunker):
    assert isinstance(semantic_chunker.MAX_CLUSTER_ELEMENTS, int)
    assert semantic_chunker.MAX_CLUSTER_ELEMENTS > 0


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_embed_calls_are_bounded_by_window(semantic_chunker, monkeypatch, kind):
    monkeypatch.setattr(semantic_chunker, "MAX_CLUSTER_ELEMENTS", 4)
    embedder = SpyEmbedder()
    chunker = _chunker(semantic_chunker, kind, embedder)

    chunker.chunk(_chunks(10))

    assert [len(call) for call in embedder.calls] == [4, 4, 2]
    assert all(len(call) <= 4 for call in embedder.calls)


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_output_equals_concatenation_of_per_window_chunk_results(
    semantic_chunker, monkeypatch, kind
):
    monkeypatch.setattr(semantic_chunker, "MAX_CLUSTER_ELEMENTS", 3)
    chunks = _chunks(8)

    expected_embedder = SpyEmbedder()
    expected_chunker = _chunker(semantic_chunker, kind, expected_embedder)
    expected = []
    for start in range(0, len(chunks), 3):
        expected.extend(expected_chunker._chunk(chunks[start:start + 3]))

    embedder = SpyEmbedder()
    chunker = _chunker(semantic_chunker, kind, embedder)
    out = chunker.chunk(chunks)

    assert out == expected
    # Window results are concatenated in input order: every source chunk of the
    # first window appears before every source chunk of the second window.
    first_window_texts = {c["text"] for c in chunks[:3]}
    second_window_texts = {c["text"] for c in chunks[3:6]}
    positions = {
        c["text"]: idx
        for idx, entry in enumerate(out)
        for c in entry["metadata"]
    }
    assert max(positions[t] for t in first_window_texts) < min(
        positions[t] for t in second_window_texts
    )


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_small_input_keeps_single_window_behavior(semantic_chunker, monkeypatch, kind):
    monkeypatch.setattr(semantic_chunker, "MAX_CLUSTER_ELEMENTS", 10)
    chunks = _chunks(5)

    expected_embedder = SpyEmbedder()
    expected_chunker = _chunker(semantic_chunker, kind, expected_embedder)
    expected = expected_chunker._chunk(chunks)

    embedder = SpyEmbedder()
    chunker = _chunker(semantic_chunker, kind, embedder)
    out = chunker.chunk(chunks)

    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == 5
    assert out == expected


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_input_at_the_limit_is_a_single_window(semantic_chunker, monkeypatch, kind):
    monkeypatch.setattr(semantic_chunker, "MAX_CLUSTER_ELEMENTS", 5)
    embedder = SpyEmbedder()
    chunker = _chunker(semantic_chunker, kind, embedder)

    chunker.chunk(_chunks(5))

    assert [len(call) for call in embedder.calls] == [5]


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_windowing_applies_after_embed_budget_split(semantic_chunker, monkeypatch, kind):
    monkeypatch.setattr(semantic_chunker, "MAX_CLUSTER_ELEMENTS", 2)
    embedder = SpyEmbedder(max_input_tokens=100)
    chunker = _chunker(semantic_chunker, kind, embedder)
    chunker.max_tokens = 2  # budget = 2 tokens -> 10 words split into 5 pieces

    chunker.chunk([{"text": " ".join(f"w{i}" for i in range(10)), "metadata": [{"page_number": 1}]}])

    assert [len(call) for call in embedder.calls] == [2, 2, 1]
