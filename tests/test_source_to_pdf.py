"""Conversion hook and helpers: non-PDF sources become temporary one-page/all-page PDFs."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest
from langchain_core.document_loaders import Blob
from PIL import Image

from grinning_cat_plus.parsers.source_to_pdf import convert_source_to_pdf
from tests.conftest import pid_alive

ODP_MIME = "application/vnd.oasis.opendocument.presentation"
DOC_MIME = "application/msword"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPT_MIME = "application/vnd.ms-powerpoint"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLS_MIME = "application/vnd.ms-excel"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
ODT_MIME = "application/vnd.oasis.opendocument.text"
ODS_MIME = "application/vnd.oasis.opendocument.spreadsheet"

LIBREOFFICE_FORMATS = [
    pytest.param(DOC_MIME, ".doc", id="doc"),
    pytest.param(DOCX_MIME, ".docx", id="docx"),
    pytest.param(PPT_MIME, ".ppt", id="ppt"),
    pytest.param(PPTX_MIME, ".pptx", id="pptx"),
    pytest.param(XLS_MIME, ".xls", id="xls"),
    pytest.param(XLSX_MIME, ".xlsx", id="xlsx"),
    pytest.param(ODT_MIME, ".odt", id="odt"),
    pytest.param(ODS_MIME, ".ods", id="ods"),
    pytest.param(ODP_MIME, ".odp", id="odp"),
    pytest.param("application/rtf", ".rtf", id="rtf"),
    pytest.param("text/rtf", ".rtf", id="rtf-alias"),
    pytest.param("text/html", ".html", id="html"),
    pytest.param("application/xhtml+xml", ".html", id="xhtml-alias"),
    pytest.param("text/plain", ".txt", id="txt"),
    pytest.param("text/csv", ".csv", id="csv"),
]

IMAGE_FORMATS = [
    pytest.param("image/png", ".png", "PNG", id="png"),
    pytest.param("image/jpeg", ".jpg", "JPEG", id="jpeg"),
    pytest.param("image/gif", ".gif", "GIF", id="gif"),
    pytest.param("image/bmp", ".bmp", "BMP", id="bmp"),
    pytest.param("image/tiff", ".tiff", "TIFF", id="tiff"),
    pytest.param("image/webp", ".webp", "WEBP", id="webp"),
]

EXCLUDED_FORMATS = [
    pytest.param("audio/mpeg", "song.mp3", id="audio-mpeg"),
    pytest.param("audio/wav", "voice.wav", id="audio-wav"),
    pytest.param("video/mp4", "clip.mp4", id="video-mp4"),
    pytest.param("application/json", "data.json", id="json"),
    pytest.param("text/markdown", "notes.md", id="markdown"),
    pytest.param("text/x-python", "script.py", id="python"),
    pytest.param("text/javascript", "app.js", id="javascript"),
]


def _blob(mime: str | None, path: str | None, data: bytes) -> Blob:
    return Blob(data=data, mimetype=mime, path=path)


def _write_image(path: Path, fmt: str) -> bytes:
    Image.new("RGB", (40, 30), (200, 10, 10)).save(path, format=fmt)
    return path.read_bytes()


@pytest.mark.parametrize("mime,source_ext", LIBREOFFICE_FORMATS)
def test_supported_formats_convert_to_pdf_via_libreoffice(
    fake_soffice, isolated_tmp, tmp_path, mime, source_ext
):
    workdir = tmp_path / "work"
    pdf = convert_source_to_pdf(_blob(mime, f"Documento è{source_ext}", b"SOURCE"), workdir)
    assert pdf is not None
    pdf = Path(pdf)
    assert pdf.is_file()
    assert pdf.suffix == ".pdf"
    assert pdf.read_bytes() == b"CONVERTED:SOURCE"
    assert pdf.resolve().is_relative_to(workdir.resolve())
    [call] = fake_soffice.calls()
    assert "--convert-to pdf " in call
    assert call.endswith(f"/input{source_ext}")
    assert f"-env:UserInstallation={(workdir / 'profile').as_uri()}" in call
    assert "Documento" not in call
    assert list(isolated_tmp.iterdir()) == []


@pytest.mark.parametrize("mime,source_ext", EXCLUDED_FORMATS)
def test_excluded_formats_return_none_without_conversion(
    fake_soffice, isolated_tmp, tmp_path, mime, source_ext
):
    workdir = tmp_path / "work"
    assert convert_source_to_pdf(_blob(mime, f"file{source_ext}", b"DATA"), workdir) is None
    assert not workdir.exists()
    assert fake_soffice.calls() == []
    assert list(isolated_tmp.iterdir()) == []


def test_excluded_mime_is_not_rescued_by_a_supported_extension(fake_soffice, tmp_path):
    workdir = tmp_path / "work"
    blob = _blob("text/markdown", "notes.txt", b"# markdown")
    assert convert_source_to_pdf(blob, workdir) is None
    assert not workdir.exists()
    assert fake_soffice.calls() == []


def test_generic_mime_falls_back_to_the_source_extension(fake_soffice, tmp_path):
    workdir = tmp_path / "work"
    blob = _blob(
        "application/octet-stream",
        "https://example.org/download/Relazione%20è.docx?token=secret",
        b"BYTES",
    )
    pdf = convert_source_to_pdf(blob, workdir)
    assert pdf is not None
    assert Path(pdf).read_bytes() == b"CONVERTED:BYTES"
    [call] = fake_soffice.calls()
    assert call.endswith("/input.docx")
    assert "example.org" not in call
    assert "token" not in call


def test_missing_mime_falls_back_to_the_source_extension_for_generic_blobs(fake_soffice, tmp_path):
    workdir = tmp_path / "work"
    pdf = convert_source_to_pdf(_blob(None, "https://example.org/a.odp", b"BYTES"), workdir)
    assert pdf is not None
    assert Path(pdf).read_bytes() == b"CONVERTED:BYTES"
    assert fake_soffice.calls()[0].endswith("/input.odp")


@pytest.mark.parametrize("mime,ext,fmt", IMAGE_FORMATS)
def test_images_convert_to_a_one_page_pdf_without_libreoffice(
    monkeypatch, isolated_tmp, tmp_path, mime, ext, fmt
):
    import pymupdf

    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    image_path = tmp_path / f"fixture{ext}"
    data = _write_image(image_path, fmt)
    workdir = tmp_path / "work"
    pdf = convert_source_to_pdf(_blob(mime, f"foto è{ext}", data), workdir)
    assert pdf is not None
    pdf = Path(pdf)
    assert pdf.is_file()
    assert pdf.suffix == ".pdf"
    assert pdf.resolve().is_relative_to(workdir.resolve())
    with pymupdf.open(str(pdf)) as doc:
        assert doc.page_count == 1
        assert doc[0].get_images(full=True)
    assert (workdir / f"input{ext}").is_file()
    assert [p.name for p in workdir.iterdir() if "è" in p.name] == []
    assert list(isolated_tmp.iterdir()) == []


def test_image_mime_alias_converts_to_pdf(monkeypatch, tmp_path):
    import pymupdf

    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    image_path = tmp_path / "fixture.jpg"
    data = _write_image(image_path, "JPEG")
    workdir = tmp_path / "work"
    pdf = convert_source_to_pdf(_blob("image/jpg", "foto.jpg", data), workdir)
    assert pdf is not None
    assert (workdir / "input.jpg").is_file()
    with pymupdf.open(str(pdf)) as doc:
        assert doc.page_count == 1


def test_image_extension_fallback_without_mime(monkeypatch, tmp_path):
    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    data = _write_image(tmp_path / "fixture.png", "PNG")
    workdir = tmp_path / "work"
    pdf = convert_source_to_pdf(_blob(None, "https://example.org/pic.png", data), workdir)
    assert pdf is not None
    assert (workdir / "input.png").is_file()


def test_corrupt_image_raises_a_clear_error_and_leaves_no_pdf(tmp_path):
    workdir = tmp_path / "work"
    blob = _blob("image/png", "foto rotta è.png", b"not an image")
    with pytest.raises(RuntimeError, match="Image conversion of foto rotta è.png failed"):
        convert_source_to_pdf(blob, workdir)
    assert [p for p in workdir.rglob("*") if p.suffix == ".pdf"] == []


def test_missing_libreoffice_raises_a_clear_diagnostic_for_supported_formats(tmp_path, monkeypatch):
    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    blob = _blob(DOCX_MIME, "Relazione è.docx", b"BYTES")
    with pytest.raises(RuntimeError, match=r"LibreOffice / soffice not found in PATH.*Relazione è\.docx"):
        convert_source_to_pdf(blob, tmp_path / "work")


def test_missing_libreoffice_does_not_fail_unsupported_formats(tmp_path, monkeypatch):
    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    blob = _blob("application/json", "data.json", b"{}")
    assert convert_source_to_pdf(blob, tmp_path / "work") is None


def test_converted_pdf_only_lives_in_the_caller_workdir(fake_soffice, isolated_tmp, tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    pdf = convert_source_to_pdf(_blob(ODP_MIME, "slides.odp", b"SLIDES"), workdir)
    assert pdf is not None
    assert Path(pdf).resolve().is_relative_to(workdir.resolve())
    assert [p for p in tmp_path.rglob("*.pdf") if p.is_file()] == [Path(pdf)]
    shutil.rmtree(workdir)
    assert list(tmp_path.rglob("*.pdf")) == []
    assert list(isolated_tmp.iterdir()) == []


def test_timeout_kills_the_process_group_and_cleanup_is_caller_owned(fake_soffice, isolated_tmp, tmp_path):
    fake_soffice.mode("hang")
    workdir = tmp_path / "work"
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="timed out after 1s"):
            convert_source_to_pdf(_blob(ODP_MIME, "slides.odp", b"SLIDES"), workdir, timeout=1)
        assert time.monotonic() - started < 10
        grandchild = fake_soffice.grandchild_pid()
        deadline = time.monotonic() + 5
        while pid_alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not pid_alive(grandchild)
        shutil.rmtree(workdir)
        assert not workdir.exists()
        assert list(isolated_tmp.iterdir()) == []
    finally:
        pid = int(fake_soffice.pid_file.read_text()) if fake_soffice.pid_file.exists() else None
        if pid and pid_alive(pid):
            os.kill(pid, 9)
