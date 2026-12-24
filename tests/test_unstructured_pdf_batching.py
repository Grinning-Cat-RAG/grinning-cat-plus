"""Bounded page-batch parsing of the active ``unstructured`` PDF parser.

The parser splits a PDF into page batches (bounded in-flight), partitions each batch,
then joins the elements back into the single-run Document list. These tests prove the
reconstruction is equivalent and that the in-flight budget is respected.
"""
from __future__ import annotations

import os
import threading
import time

import pytest
from grinning_cat_plus.parsers.unstructured_parser import UnstructuredParser
from langchain_core.document_loaders import Blob

PDF_MIME = "application/pdf"

# Heavy text so language detection has signal; the pages mix languages on purpose.
_PAGE_TEXTS = [
    (
        "Chapter one. The quick brown fox jumps over the lazy dog. Software engineering "
        "practices, testing, and continuous integration are discussed in detail here."
    ),
    (
        "Chapitre deux. Le renard brun rapide saute par-dessus le chien paresseux. Ce document "
        "traite du genie logiciel, des tests automatises et de l'integration continue."
    ),
    (
        "Capitolo tre. Il rapido volpe marrone salta sopra il cane pigro. Questo documento parla "
        "di ingegneria del software, di test automatici e di integrazione continua."
    ),
    (
        "Chapter four. More text about parsing, chunking and retrieval augmented generation "
        "pipelines in the Grinning Cat ecosystem, with enough words for detection."
    ),
    (
        "Chapter five. Final page about bounded memory, thread pools and page batches so a huge "
        "PDF never renders every page at the same time and the host does not run out of memory."
    ),
]


def _wrap(text: str, width: int = 90) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf(path, texts):
    """Build a minimal, text-bearing multi-page PDF from raw bytes (no external dependency).

    Objects: 1 catalog, 2 pages, 3 shared Helvetica font, then a page + content stream per
    text. It is valid enough for ``unstructured`` ``fast`` to extract the text of every page.
    """
    page_ids = []  # (page object number, content stream object number)
    next_id = 4
    for _ in texts:
        page_ids.append((next_id, next_id + 1))
        next_id += 2

    kids = " ".join(f"{page} 0 R" for page, _ in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {len(texts)} /Kids [ {kids} ] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for text, (_, content_obj) in zip(texts, page_ids):
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>"
            ).encode()
        )
        draws = " ".join(f"({_pdf_escape(line)}) Tj T*" for line in _wrap(text))
        payload = f"BT /F1 11 Tf 72 720 Td 14 TL {draws} ET".encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(payload)).encode() + b" >>\nstream\n" + payload + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"

    xref_start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n"
    ).encode()

    data = bytes(out)
    path.write_bytes(data)
    return data


def _normalized(metadata: dict) -> dict:
    """Drop the fields a whole-file run and a page-batch run cannot share verbatim."""
    return {
        key: value
        for key, value in metadata.items()
        if key not in {"languages", "last_modified", "file_directory"}
    }


def test_batched_reconstruction_equals_single_run(tmp_path, isolated_tmp):
    pdf_bytes = _make_pdf(tmp_path / "doc.pdf", _PAGE_TEXTS)
    blob = Blob(data=pdf_bytes, mimetype=PDF_MIME, path="doc.pdf")

    # One batch: exactly the old whole-file partition call.
    single = list(UnstructuredParser(strategy="fast", pages_per_batch=len(_PAGE_TEXTS)).lazy_parse(blob))
    # One page per batch with a small in-flight budget: the bounded implementation.
    batched = list(
        UnstructuredParser(strategy="fast", pages_per_batch=1, max_in_flight=2).lazy_parse(blob)
    )

    assert [doc.page_content for doc in batched] == [doc.page_content for doc in single]
    assert [doc.metadata.get("page_number") for doc in batched] == [
        doc.metadata.get("page_number") for doc in single
    ]
    # Every page of the fixture yields elements, so batching is genuinely multi-page.
    assert {doc.metadata.get("page_number") for doc in batched} == set(range(1, len(_PAGE_TEXTS) + 1))
    assert [_normalized(doc.metadata) for doc in batched] == [
        _normalized(doc.metadata) for doc in single
    ]
    # The fields that a page-batch run computes differently are normalized within the run
    # (every element shares one value, like the single run) and languages match the single run.
    assert len({doc.metadata.get("last_modified") for doc in batched}) <= 1
    assert len({doc.metadata.get("file_directory") for doc in batched}) <= 1
    assert [doc.metadata.get("languages") for doc in batched] == [
        doc.metadata.get("languages") for doc in single
    ]
    # The source name wins and is carried by every element, like the single run.
    assert {doc.metadata.get("filename") for doc in batched} == {"doc.pdf"}

    assert list(isolated_tmp.iterdir()) == []


class _Meta:
    def __init__(self, data: dict):
        self._data = data
        self.languages = data.get("languages")

    def to_dict(self) -> dict:
        return dict(self._data)


class _Element:
    def __init__(self, text: str, metadata: dict):
        self.text = text
        self.metadata = _Meta(metadata)

    def __str__(self) -> str:
        return self.text


@pytest.fixture
def tracking_partition(monkeypatch):
    """Fake partitioner that reads the real batch file and tracks in-flight pages."""
    import pypdf
    from unstructured.partition import auto

    lock = threading.Lock()
    state = {"current": 0, "peak": 0, "max_call": 0, "calls": 0}

    def fake(filename=None, **kwargs):
        pages = len(pypdf.PdfReader(filename).pages)
        first = int(kwargs.get("starting_page_number", 1))
        with lock:
            state["current"] += pages
            state["peak"] = max(state["peak"], state["current"])
            state["max_call"] = max(state["max_call"], pages)
            state["calls"] += 1
        try:
            time.sleep(0.05)  # keep the batch in flight so concurrency can overlap
            return [_Element(f"page {first + i}", {"page_number": first + i}) for i in range(pages)]
        finally:
            with lock:
                state["current"] -= pages

    monkeypatch.setattr(auto, "partition", fake)
    return state


def _blank_pdf(path, pages: int) -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path.read_bytes()


def test_large_pdf_stays_within_in_flight_ceiling(tracking_partition, tmp_path, isolated_tmp):
    total_pages = 24
    blob = Blob(data=_blank_pdf(tmp_path / "big.pdf", total_pages), mimetype=PDF_MIME, path="big.pdf")

    docs = list(
        UnstructuredParser(strategy="hi_res", pages_per_batch=2, max_in_flight=3).lazy_parse(blob)
    )

    assert tracking_partition["max_call"] <= 2  # no single call loads more than a batch
    assert tracking_partition["peak"] <= 2 * 3  # at most max_in_flight batches at once
    assert tracking_partition["peak"] < total_pages  # the whole PDF is never in flight
    assert tracking_partition["calls"] >= total_pages // 2
    assert [doc.metadata["page_number"] for doc in docs] == list(range(1, total_pages + 1))
    assert [doc.page_content for doc in docs] == [f"page {i}" for i in range(1, total_pages + 1)]
    assert list(isolated_tmp.iterdir()) == []


PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def test_characterization_current_unstructured_parser_contract(tmp_path, isolated_tmp):
    """Pin the pre-streaming UnstructuredParser behavior the page provider must preserve."""
    pdf_bytes = _make_pdf(tmp_path / "doc.pdf", _PAGE_TEXTS)
    blob = Blob(data=pdf_bytes, mimetype=PDF_MIME, path="doc.pdf")

    single = list(
        UnstructuredParser(strategy="fast", pages_per_batch=len(_PAGE_TEXTS)).lazy_parse(blob)
    )
    batched = list(
        UnstructuredParser(strategy="fast", pages_per_batch=1, max_in_flight=2).lazy_parse(blob)
    )

    assert [doc.page_content for doc in batched] == [doc.page_content for doc in single]
    assert [doc.metadata.get("page_number") for doc in batched] == [
        doc.metadata.get("page_number") for doc in single
    ]
    assert [_normalized(doc.metadata) for doc in batched] == [
        _normalized(doc.metadata) for doc in single
    ]
    assert [doc.metadata.get("languages") for doc in batched] == [
        doc.metadata.get("languages") for doc in single
    ]
    assert {doc.metadata.get("filename") for doc in batched} == {"doc.pdf"}
    assert list(isolated_tmp.iterdir()) == []


def test_characterization_non_pdf_path_unchanged(monkeypatch, isolated_tmp):
    """Non-PDF formats still use one partition call with the forced MIME and slide metadata."""
    import unstructured.partition.auto as auto

    calls = []

    def fake_partition(filename, **kwargs):
        calls.append({"filename": filename, "exists": os.path.exists(filename), **kwargs})
        return [_Element("hello", {"page_number": 1})]

    monkeypatch.setattr(auto, "partition", fake_partition)
    docs = list(
        UnstructuredParser(strategy="fast").lazy_parse(
            Blob(data=b"PK", mimetype=PPTX_MIME, path="deck.odp")
        )
    )

    assert len(calls) == 1
    assert calls[0]["content_type"] == PPTX_MIME
    assert calls[0]["filename"].endswith(".pptx")
    assert calls[0]["exists"]
    assert calls[0]["metadata_filename"] == "deck.odp"
    assert [doc.page_content for doc in docs] == ["hello"]
    assert docs[0].metadata == {"page_number": 1, "slide": 1}
    assert list(isolated_tmp.iterdir()) == []
