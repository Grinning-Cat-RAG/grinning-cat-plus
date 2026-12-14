"""``page_start``/``page_end`` on every chunk, lifted from ``source_chunks[].metadata.page_number``.

The chunker keeps the merged chunk and its ``source_chunks`` unchanged: it only adds the min/max
page number of the elements that ended up in the chunk, so a citation can point at the pages.
"""
from __future__ import annotations

import asyncio
import importlib
import sys
import types

import pytest
from langchain_core.documents import Document


@pytest.fixture(scope="module")
def custom():
    class _BaseChunker:
        def __init__(self):
            self._splitter = None

        @property
        def splitter(self):
            if self._splitter is None:
                self._splitter = self._get_splitter()
            return self._splitter

    class _EmbeddedBaseChunker(_BaseChunker):
        async def _ensure_embedder(self):
            return None

    cat = types.ModuleType("cat")
    cat.BaseChunker = _BaseChunker
    cat.EmbeddedBaseChunker = _EmbeddedBaseChunker
    cat.Embeddings = object

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "cat", cat)
        module = importlib.import_module("grinning_cat_plus.chunkers.custom")
        yield module
        sys.modules.pop("grinning_cat_plus.chunkers.custom", None)


class GroupingSplitter:
    """Splitter double: returns one chunk per ``size`` consecutive elements, keeping their metadata."""

    def __init__(self, size: int, extra_keys: bool = False):
        self.size = size
        self.extra_keys = extra_keys

    def chunk(self, chunks):
        items = list(chunks)
        out = []
        for start in range(0, len(items), self.size):
            group = items[start:start + self.size]
            entry = {"text": " ".join(c["text"] for c in group), "metadata": group}
            if self.extra_keys:
                entry.update(has_formula=False, formula_count=0)
            out.append(entry)
        return out


def _semantic(custom, kind, splitter):
    cls = custom.MathAwareSemanticChunker if kind == "math" else custom.SemanticChunker
    chunker = cls.__new__(cls)
    custom.BaseChunker.__init__(chunker)
    chunker._splitter = splitter
    return chunker


def _elements(pages):
    return [
        Document(page_content=f"e{index}", metadata={"page_number": page, "source": "a.pdf"})
        for index, page in enumerate(pages)
    ]


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_page_range_is_the_min_and_max_of_source_chunks(custom, kind):
    docs = _elements([5, 2, 9, 2])
    chunker = _semantic(custom, kind, GroupingSplitter(size=10, extra_keys=kind == "math"))

    [chunk] = asyncio.run(chunker.split_documents(docs))

    assert chunk.metadata["page_start"] == 2
    assert chunk.metadata["page_end"] == 9
    # the merged chunk and its source_chunks are unchanged: only the range is added
    assert [c["metadata"]["page_number"] for c in chunk.metadata["source_chunks"]] == [5, 2, 9, 2]
    assert all("page_start" not in c["metadata"] for c in chunk.metadata["source_chunks"])


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_each_chunk_gets_its_own_range(custom, kind):
    docs = _elements([1, 3, 20, 4])
    chunker = _semantic(custom, kind, GroupingSplitter(size=2, extra_keys=kind == "math"))

    chunks = asyncio.run(chunker.split_documents(docs))

    assert [(c.metadata["page_start"], c.metadata["page_end"]) for c in chunks] == [(1, 3), (4, 20)]


@pytest.mark.parametrize("kind", ["semantic", "math"])
def test_chunks_without_pages_get_no_range(custom, kind):
    docs = [Document(page_content=f"e{i}", metadata={"source": "notes.txt"}) for i in range(3)]
    chunker = _semantic(custom, kind, GroupingSplitter(size=10, extra_keys=kind == "math"))

    [chunk] = asyncio.run(chunker.split_documents(docs))

    assert "page_start" not in chunk.metadata and "page_end" not in chunk.metadata


def test_page_range_helper_falls_back_to_own_page_number(custom):
    assert custom._page_range({"source_chunks": []}) == {}
    assert custom._page_range({"page_number": 4}) == {"page_start": 4, "page_end": 4}
    assert custom._page_range(
        {"source_chunks": [{"metadata": {"page_number": 2}}, {"metadata": {"page_number": 7}}]}
    ) == {"page_start": 2, "page_end": 7}
    assert custom._page_range({"source_chunks": [{"metadata": {}}, {"metadata": {"page_number": None}}]}) == {}
