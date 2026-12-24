"""Characterization of the pre-existing non-PDF LibreOffice conversion behavior."""
from __future__ import annotations

from langchain_core.document_loaders import Blob

from grinning_cat_plus.parsers.conversion_parser import (
    DOCX_MIME,
    PPTX_MIME,
    LibreOfficeConversionParser,
)
from tests.test_conversion_parser import ODP_MIME, RecordingParser

ODT_MIME = "application/vnd.oasis.opendocument.text"
ZIP_MAGIC = b"PK\x03\x04"


def test_characterize_docx_target_conversion(fake_soffice, isolated_tmp):
    inner = RecordingParser()
    parser = LibreOfficeConversionParser(inner, source_ext=".odt", target_ext="docx")
    docs = list(parser.lazy_parse(Blob(data=b"BYTES", mimetype=ODT_MIME, path="doc.odt")))
    assert [doc.page_content for doc in docs] == ["doc0", "doc1"]
    [received] = inner.blobs
    assert received.mimetype == DOCX_MIME
    assert received.as_bytes() == b"CONVERTED:BYTES"
    assert received.source == "doc.odt"
    [call] = fake_soffice.calls()
    assert "--convert-to docx " in call
    assert call.endswith("/input.odt")
    assert list(isolated_tmp.iterdir()) == []


def test_characterize_pptx_target_conversion(fake_soffice, isolated_tmp):
    inner = RecordingParser()
    parser = LibreOfficeConversionParser(inner, source_ext=".odp", target_ext="pptx")
    docs = list(parser.lazy_parse(Blob(data=b"BYTES", mimetype=ODP_MIME, path="slides.odp")))
    assert [doc.page_content for doc in docs] == ["doc0", "doc1"]
    [received] = inner.blobs
    assert received.mimetype == PPTX_MIME
    assert received.as_bytes() == b"CONVERTED:BYTES"
    assert received.source == "slides.odp"
    [call] = fake_soffice.calls()
    assert "--convert-to pptx " in call
    assert call.endswith("/input.odp")
    assert list(isolated_tmp.iterdir()) == []


def test_characterize_legacy_zip_shortcut_still_applies_for_non_pdf_targets(fake_soffice, isolated_tmp):
    for source_mime, source_ext, target_ext, target_mime in (
        ("application/msword", ".doc", "docx", DOCX_MIME),
        ("application/vnd.ms-powerpoint", ".ppt", "pptx", PPTX_MIME),
    ):
        inner = RecordingParser()
        data = ZIP_MAGIC + b"already ooxml"
        parser = LibreOfficeConversionParser(inner, source_ext=source_ext, target_ext=target_ext)
        list(parser.lazy_parse(Blob(data=data, mimetype=source_mime, path=f"legacy{source_ext}")))
        [received] = inner.blobs
        assert received.mimetype == target_mime
        assert received.as_bytes() == data
    assert fake_soffice.calls() == []
    assert list(isolated_tmp.iterdir()) == []
