"""Per-page provider tests for the PLUS ``UnstructuredParser``.

The provider parses one one-page PDF at a time (no batch accumulation, no thread pool) and
returns that page's text Documents plus decoded image records. Whole-document language
normalization is deferred to ``finalize_pdf_documents`` so the result matches a single
whole-file ``partition`` run.
"""
from __future__ import annotations

import base64
import os

import pytest
from langchain_core.document_loaders import Blob
from langchain_core.documents import Document

from grinning_cat_plus.parsers.unstructured_parser import UnstructuredParser
from tests.test_unstructured_pdf_batching import (
    _PAGE_TEXTS,
    _Element,
    _make_pdf,
    _normalized,
)

# The core protocol lives in the host repository; skip these tests when the plugin is run
# standalone without the core installed (the plugin's own tests still run).
os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")
os.environ.setdefault("CAT_CRYPTO_SALT", "test_salt")
os.environ.setdefault("CAT_CRYPTO_KEY", "test_key")
pdf_streaming = pytest.importorskip("cat.core_plugins.base_plugin.parsers.pdf_streaming")

PdfPageProvider = pdf_streaming.PdfPageProvider
PdfStreamingOptions = pdf_streaming.PdfStreamingOptions
reconstruct_pdf_documents = pdf_streaming.reconstruct_pdf_documents
resolve_pdf_page_provider = pdf_streaming.resolve_pdf_page_provider
stream_pdf_pages = pdf_streaming.stream_pdf_pages

PDF_MIME = "application/pdf"


class _RecordingSink:
    def __init__(self):
        self.writes: list[tuple[int, bytes]] = []

    def write_page(self, page: int, data: bytes) -> None:
        self.writes.append((page, data))


def test_unstructured_parser_implements_pdf_page_provider():
    parser = UnstructuredParser(
        strategy="hi_res",
        extract_image_block_to_payload=True,
        extract_image_block_types=["Image", "Table"],
        languages=["eng", "ita"],
        password="secret",
        max_in_flight=3,
    )

    assert isinstance(parser, PdfPageProvider)
    assert resolve_pdf_page_provider({"application/pdf": parser}) is parser
    options = parser.pdf_streaming_options()
    assert isinstance(options, PdfStreamingOptions)
    assert options.mode == "page"
    assert options.password == "secret"
    assert options.max_in_flight == 3


def test_parse_pdf_page_forwards_options_and_returns_text_and_images(
    monkeypatch, tmp_path, isolated_tmp
):
    import unstructured.partition.auto as auto

    calls = []

    def fake_partition(filename, **kwargs):
        calls.append({"filename": filename, "exists": os.path.exists(filename), **kwargs})
        page = int(kwargs["starting_page_number"])
        return [
            _Element("first", {"page_number": page, "languages": ["eng"], "filename": "doc.pdf"}),
            _Element(
                "",
                {
                    "page_number": page,
                    "image_base64": base64.b64encode(b"img-bytes").decode(),
                    "image_mime_type": "image/png",
                    "languages": ["eng"],
                    "filename": "doc.pdf",
                },
            ),
            _Element("second", {"page_number": page, "languages": ["eng"], "filename": "doc.pdf"}),
        ]

    monkeypatch.setattr(auto, "partition", fake_partition)
    parser = UnstructuredParser(
        strategy="hi_res",
        extract_image_block_to_payload=True,
        extract_image_block_types=["Image", "Table"],
        languages=["eng", "ita"],
        process_attachments=False,
        password="secret",
        max_in_flight=3,
    )
    one_page = _make_pdf(tmp_path / "one.pdf", ["Page text"])

    docs, images = parser.parse_pdf_page(one_page, 2, {"source": "doc.pdf"})

    [call] = calls
    assert call["starting_page_number"] == 3
    assert call["metadata_filename"] == "doc.pdf"
    assert call["filename"].endswith(".pdf")
    assert call["exists"]
    assert call["strategy"] == "hi_res"
    assert call["extract_image_block_to_payload"] is True
    assert call["extract_image_block_types"] == ["Image", "Table"]
    assert call["languages"] == ["eng", "ita"]
    assert call["process_attachments"] is False
    assert call["password"] == "secret"

    assert [doc.page_content for doc in docs] == ["first", "", "second"]
    assert [doc.metadata["page_number"] for doc in docs] == [3, 3, 3]
    assert all("image_base64" not in doc.metadata for doc in docs)
    assert len(images) == 1
    assert images[0]["image_bytes"] == b"img-bytes"
    assert images[0]["image_mime_type"] == "image/png"
    assert images[0]["metadata"]["page_number"] == 3
    assert "image_base64" not in images[0]["metadata"]
    assert list(isolated_tmp.glob("*.pdf")) == []

    # A second page call returns only its own elements: no cross-page accumulation.
    second_docs, second_images = parser.parse_pdf_page(one_page, 0, {"source": "doc.pdf"})
    assert [doc.page_content for doc in docs] == ["first", "", "second"]
    assert [doc.metadata["page_number"] for doc in docs] == [3, 3, 3]
    assert [doc.metadata["page_number"] for doc in second_docs] == [1, 1, 1]
    assert len(images) == 1 and len(second_images) == 1
    assert list(isolated_tmp.glob("*.pdf")) == []


def test_parse_pdf_page_does_not_use_batch_helpers_or_thread_pool(
    monkeypatch, tmp_path, isolated_tmp
):
    import unstructured.partition.auto as auto

    def fake_partition(filename, **kwargs):
        page = int(kwargs["starting_page_number"])
        return [_Element("page", {"page_number": page})]

    def fail(*args, **kwargs):
        raise AssertionError("streaming path must not use batch helpers or a thread pool")

    monkeypatch.setattr(auto, "partition", fake_partition)
    monkeypatch.setattr(UnstructuredParser, "_partition_pdf", fail)
    monkeypatch.setattr(UnstructuredParser, "_partition_page_range", fail)
    monkeypatch.setattr("grinning_cat_plus.parsers.unstructured_parser.ThreadPoolExecutor", fail)

    parser = UnstructuredParser(strategy="fast")
    docs, images = parser.parse_pdf_page(
        _make_pdf(tmp_path / "one.pdf", ["x"]), 0, {"source": "one.pdf"}
    )

    assert [doc.page_content for doc in docs] == ["page"]
    assert docs[0].metadata["page_number"] == 1
    assert images == []
    assert list(isolated_tmp.glob("*.pdf")) == []


def test_stream_pdf_pages_matches_whole_document_and_normalizes_languages(
    tmp_path, isolated_tmp
):
    pdf_bytes = _make_pdf(tmp_path / "doc.pdf", _PAGE_TEXTS)
    blob = Blob(data=pdf_bytes, mimetype=PDF_MIME, path="doc.pdf")

    expected = list(
        UnstructuredParser(
            strategy="fast", pages_per_batch=len(_PAGE_TEXTS)
        ).lazy_parse(blob)
    )

    parser = UnstructuredParser(strategy="fast")
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(pdf_bytes, parser, sink, metadata={"source": "doc.pdf"})
    )

    assert [result.page for result in results] == list(range(1, len(_PAGE_TEXTS) + 1))
    assert [page for page, _ in sink.writes] == list(range(1, len(_PAGE_TEXTS) + 1))
    for result in results:
        assert result.documents
        assert {doc.metadata.get("page_number") for doc in result.documents} == {result.page}

    page_docs = [doc for result in results for doc in result.documents]
    # Per-page detection sees different languages; finalize must normalize over all pages.
    assert len({tuple(doc.metadata.get("languages") or ()) for doc in page_docs}) > 1

    finalized = parser.finalize_pdf_documents(page_docs)

    assert [doc.page_content for doc in finalized] == [doc.page_content for doc in expected]
    assert [doc.metadata.get("page_number") for doc in finalized] == [
        doc.metadata.get("page_number") for doc in expected
    ]
    assert [_normalized(doc.metadata) for doc in finalized] == [
        _normalized(doc.metadata) for doc in expected
    ]
    assert [doc.metadata.get("languages") for doc in finalized] == [
        doc.metadata.get("languages") for doc in expected
    ]
    assert [doc.metadata.get("file_directory") for doc in finalized] == [
        doc.metadata.get("file_directory") for doc in expected
    ]
    assert {doc.metadata.get("filename") for doc in finalized} == {"doc.pdf"}
    assert reconstruct_pdf_documents(
        finalized, parser.pdf_streaming_options(), {"source": "doc.pdf"}
    ) == finalized
    assert list(isolated_tmp.glob("*.pdf")) == []


def test_finalize_pdf_documents_uses_whole_document_normalization(monkeypatch):
    import unstructured.partition.common.lang as lang

    parser = UnstructuredParser(strategy="fast")
    docs = [
        Document(page_content="alpha", metadata={"page_number": 1, "languages": ["eng"]}),
        Document(page_content="beta", metadata={"page_number": 2, "languages": ["ita"]}),
    ]
    calls = []

    def fake_apply(elements, languages):
        calls.append(([element.text for element in elements], languages))
        for element in elements:
            element.metadata.languages = ["eng"]
        return iter(elements)

    monkeypatch.setattr(lang, "apply_lang_metadata", fake_apply)

    finalized = parser.finalize_pdf_documents(docs)

    assert calls == [(["alpha", "beta"], None)]
    assert [doc.page_content for doc in finalized] == ["alpha", "beta"]
    assert [doc.metadata["languages"] for doc in finalized] == [["eng"], ["eng"]]


def test_finalize_pdf_documents_keeps_explicit_languages():
    parser = UnstructuredParser(strategy="fast", languages=["eng", "ita"])
    docs = [
        Document(page_content="alpha", metadata={"page_number": 1, "languages": ["eng", "ita"]}),
        Document(page_content="beta", metadata={"page_number": 2, "languages": ["eng", "ita"]}),
    ]

    assert parser.finalize_pdf_documents(docs) == docs


def test_stream_pdf_pages_does_not_use_batch_helpers_or_thread_pool(
    monkeypatch, tmp_path, isolated_tmp
):
    import unstructured.partition.auto as auto

    def fake_partition(filename, **kwargs):
        page = int(kwargs["starting_page_number"])
        return [_Element(f"page {page}", {"page_number": page, "languages": ["eng"]})]

    def fail(*args, **kwargs):
        raise AssertionError("streaming path must not use batch helpers or a thread pool")

    monkeypatch.setattr(auto, "partition", fake_partition)
    monkeypatch.setattr(UnstructuredParser, "_partition_pdf", fail)
    monkeypatch.setattr(UnstructuredParser, "_partition_page_range", fail)
    monkeypatch.setattr("grinning_cat_plus.parsers.unstructured_parser.ThreadPoolExecutor", fail)

    pdf_bytes = _make_pdf(tmp_path / "doc.pdf", ["one", "two", "three"])
    parser = UnstructuredParser(strategy="fast")
    sink = _RecordingSink()
    results = list(
        stream_pdf_pages(pdf_bytes, parser, sink, metadata={"source": "doc.pdf"})
    )

    assert [result.page for result in results] == [1, 2, 3]
    assert [result.documents[0].page_content for result in results] == [
        "page 1",
        "page 2",
        "page 3",
    ]
    assert [result.documents[0].metadata["page_number"] for result in results] == [1, 2, 3]
    assert [page for page, _ in sink.writes] == [1, 2, 3]
    assert list(isolated_tmp.glob("*.pdf")) == []


def test_parse_pdf_page_propagates_partition_error_and_cleans_temp(
    monkeypatch, tmp_path, isolated_tmp
):
    import unstructured.partition.auto as auto

    def boom(filename, **kwargs):
        raise ValueError("bad page")

    monkeypatch.setattr(auto, "partition", boom)
    parser = UnstructuredParser(strategy="fast")

    with pytest.raises(ValueError, match="bad page"):
        parser.parse_pdf_page(
            _make_pdf(tmp_path / "one.pdf", ["x"]), 0, {"source": "one.pdf"}
        )

    assert list(isolated_tmp.glob("*.pdf")) == []


def test_parse_pdf_page_corrupt_pdf_returns_empty_and_cleans_temp(isolated_tmp):
    parser = UnstructuredParser(strategy="fast")

    docs, images = parser.parse_pdf_page(b"%PDF-1.4 not a pdf", 0, {"source": "bad.pdf"})

    assert docs == []
    assert images == []
    assert list(isolated_tmp.glob("*.pdf")) == []
