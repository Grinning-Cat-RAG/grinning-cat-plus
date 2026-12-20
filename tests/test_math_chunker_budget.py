"""Token-budget enforcement after formula restoration in ``MathAwareSemanticChunker``.

Formulas are protected with short placeholders while chunks are merged, so the
protected text can fit the budget while the restored text does not. The chunker
must enforce the budget on the restored text and split an oversized restored
chunk without dropping text or looping on a single huge formula.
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


class FakeEmbedder:
    """Deterministic embedder: one token per whitespace-separated word."""

    def __init__(self, max_input_tokens: int = 100):
        self.max_input_tokens = max_input_tokens

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def embed_documents(self, texts):
        # Identical vectors keep every chunk in one cluster (no network).
        return [[1.0, 0.0, 0.0] for _ in texts]


def _chunker(module, max_input_tokens: int = 100):
    chunker = module.MathAwareSemanticChunker(
        max_tokens=10_000,
        cluster_threshold=0.5,
        similarity_threshold=0.5,
        formula_context_boost=0.3,
    )
    chunker.embedder = FakeEmbedder(max_input_tokens=max_input_tokens)
    return chunker


def _formula(words: int) -> str:
    return "$$ " + " ".join(["x"] * words) + " $$"


def test_restored_formulas_are_counted_against_the_budget(semantic_chunker):
    chunker = _chunker(semantic_chunker, max_input_tokens=100)
    budget = chunker._token_budget()
    formulas = [f"$$ {' '.join(['x'] * 20)} f{i} $$" for i in range(10)]
    chunks = [
        {"text": f"alpha {formula}", "metadata": [{"page_number": i}]}
        for i, formula in enumerate(formulas)
    ]

    out = chunker.chunk(chunks)

    assert len(out) > 1
    assert all(chunker._count_tokens(c["text"]) <= budget for c in out)
    assert all(c["has_formula"] for c in out)
    assert sum(c["formula_count"] for c in out) == len(formulas)
    joined = " ".join(c["text"] for c in out)
    assert all(formula in joined for formula in formulas)
    assert all(c["metadata"] for c in out)


def test_formula_free_chunks_merge_as_before(semantic_chunker):
    chunker = _chunker(semantic_chunker, max_input_tokens=100)
    chunks = [
        {"text": "alpha beta gamma", "metadata": [{"page_number": i}]}
        for i in range(3)
    ]

    out = chunker.chunk(chunks)

    assert len(out) == 1
    assert out[0]["text"] == "alpha beta gamma alpha beta gamma alpha beta gamma"
    assert out[0]["has_formula"] is False
    assert out[0]["formula_count"] == 0
    assert "oversized_formula" not in out[0]


def test_semantic_chunker_formula_free_behavior_unchanged(semantic_chunker):
    chunker = semantic_chunker.SemanticChunker(
        max_tokens=10_000,
        cluster_threshold=0.5,
        similarity_threshold=0.5,
    )
    chunker.embedder = FakeEmbedder(max_input_tokens=100)
    chunks = [
        {"text": "alpha beta gamma", "metadata": [{"page_number": i}]}
        for i in range(3)
    ]

    out = chunker.chunk(chunks)

    assert len(out) == 1
    assert out[0]["text"] == "alpha beta gamma alpha beta gamma alpha beta gamma"


def test_single_oversized_formula_is_kept_atomic(semantic_chunker):
    chunker = _chunker(semantic_chunker, max_input_tokens=100)
    budget = chunker._token_budget()
    formula = _formula(200)
    assert chunker._count_tokens(formula) > budget

    out = chunker.chunk([{"text": formula, "metadata": [{"page_number": 1}]}])

    assert len(out) == 1
    assert out[0]["text"] == formula
    assert out[0]["has_formula"] is True
    assert out[0]["formula_count"] == 1
    assert out[0]["oversized_formula"] is True


def test_oversized_formula_with_surrounding_text_does_not_drop_text(semantic_chunker):
    chunker = _chunker(semantic_chunker, max_input_tokens=100)
    formula = _formula(200)
    text = f"intro {formula} outro"

    out = chunker.chunk([{"text": text, "metadata": [{"page_number": 1}]}])

    assert any(c.get("oversized_formula") for c in out)
    joined = " ".join(c["text"] for c in out)
    assert "intro" in joined and "outro" in joined
    assert formula in joined
    assert sum(c["text"].count("$$") for c in out) == 2


def test_oversized_formula_free_input_is_split_without_dropping_words(semantic_chunker):
    chunker = _chunker(semantic_chunker, max_input_tokens=100)
    budget = chunker._token_budget()
    words = [f"w{i}" for i in range(200)]
    text = " ".join(words)

    out = chunker.chunk([{"text": text, "metadata": [{"page_number": 1}]}])

    assert all(chunker._count_tokens(c["text"]) <= budget for c in out)
    assert " ".join(c["text"] for c in out).split() == words
