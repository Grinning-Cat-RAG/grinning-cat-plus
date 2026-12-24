"""Convert approved non-PDF sources into temporary PDFs for page-streaming parsing.

The core hook ``rabbithole_converts_source_to_pdf`` delegates here. Office/ODF, RTF, HTML,
TXT and CSV go through LibreOffice with the ``pdf`` target (isolated profile, timeout and
process-group cleanup in ``libreoffice.convert``); images are wrapped into a one-page PDF
with PyMuPDF. Every file is written inside the caller-owned ``workdir`` using fixed ASCII
input names, and the caller deletes ``workdir`` after parsing: the full converted PDF is
never persisted as an artifact. Audio/video, JSON, Markdown, code and all other formats
return ``None``.
"""
from __future__ import annotations

import io
from pathlib import Path
from urllib.parse import urlparse

from langchain_core.document_loaders import Blob

from . import libreoffice

LIBREOFFICE_MIME_TO_EXT: dict[str, str] = {
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.ms-powerpoint": ".ppt",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.presentation": ".odp",
    "application/rtf": ".rtf",
    "text/rtf": ".rtf",
    "application/x-rtf": ".rtf",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/csv": ".csv",
    "application/csv": ".csv",
    "text/x-csv": ".csv",
}

IMAGE_MIME_TO_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/pjpeg": ".jpg",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/x-ms-bmp": ".bmp",
    "image/x-bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/tif": ".tiff",
    "image/x-tiff": ".tiff",
    "image/webp": ".webp",
}

_LIBREOFFICE_EXT_TO_EXT: dict[str, str] = {
    ".doc": ".doc",
    ".docx": ".docx",
    ".ppt": ".ppt",
    ".pptx": ".pptx",
    ".xls": ".xls",
    ".xlsx": ".xlsx",
    ".odt": ".odt",
    ".ods": ".ods",
    ".odp": ".odp",
    ".rtf": ".rtf",
    ".html": ".html",
    ".htm": ".html",
    ".txt": ".txt",
    ".csv": ".csv",
}

_IMAGE_EXT_TO_EXT: dict[str, str] = {
    ".png": ".png",
    ".jpg": ".jpg",
    ".jpeg": ".jpg",
    ".gif": ".gif",
    ".bmp": ".bmp",
    ".tiff": ".tiff",
    ".tif": ".tiff",
    ".webp": ".webp",
}

_GENERIC_MIMES = frozenset({"", "application/octet-stream", "binary/octet-stream", "application/unknown"})


def _normalized_mime(blob: Blob) -> str:
    return (blob.mimetype or "").split(";", 1)[0].strip().lower()


def _source_extension(blob: Blob) -> str | None:
    metadata = blob.metadata or {}
    candidates = [blob.path, blob.source]
    for key in ("filename", "file_name", "name"):
        if metadata.get(key):
            candidates.append(str(metadata[key]))
    for candidate in candidates:
        if not candidate:
            continue
        parsed = urlparse(str(candidate))
        path = parsed.path if parsed.scheme else str(candidate)
        ext = Path(path).suffix.lower()
        if ext:
            return ext
    return None


def _format_for(blob: Blob) -> tuple[str, str] | None:
    """Return ``(kind, canonical_ext)`` for supported sources, or ``None`` when excluded."""
    mime = _normalized_mime(blob)
    if mime in LIBREOFFICE_MIME_TO_EXT:
        return "libreoffice", LIBREOFFICE_MIME_TO_EXT[mime]
    if mime in IMAGE_MIME_TO_EXT:
        return "image", IMAGE_MIME_TO_EXT[mime]
    if mime in _GENERIC_MIMES:
        ext = _source_extension(blob)
        if ext in _LIBREOFFICE_EXT_TO_EXT:
            return "libreoffice", _LIBREOFFICE_EXT_TO_EXT[ext]
        if ext in _IMAGE_EXT_TO_EXT:
            return "image", _IMAGE_EXT_TO_EXT[ext]
    return None


def _display_name(blob: Blob, ext: str) -> str:
    metadata = blob.metadata or {}
    for candidate in (blob.source, blob.path, metadata.get("filename"), metadata.get("file_name"), metadata.get("name")):
        if candidate:
            return str(candidate)
    return f"{ext.lstrip('.').upper()} file"


def _image_to_pdf(source: Path, target: Path, display_name: str) -> Path:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is required to convert images to PDF: install it to ingest "
            f"{display_name}."
        ) from exc

    target.unlink(missing_ok=True)
    try:
        try:
            with pymupdf.open(str(source)) as image_doc:
                if image_doc.page_count < 1:
                    raise ValueError("the image has no pages")
                rect = image_doc[0].rect
            image_kwargs = {"filename": str(source)}
        except Exception:
            # Formats MuPDF cannot decode directly (e.g. WebP): decode with Pillow and insert as PNG.
            from PIL import Image

            with Image.open(source) as image:
                width, height = image.size
                if width < 1 or height < 1:
                    raise ValueError("the image has no pixels")
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format="PNG")
            rect = pymupdf.Rect(0, 0, width, height)
            image_kwargs = {"stream": buffer.getvalue()}
        pdf = pymupdf.open()
        try:
            page = pdf.new_page(width=rect.width, height=rect.height)
            page.insert_image(page.rect, **image_kwargs)
            pdf.save(str(target))
        finally:
            pdf.close()
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Image conversion of {display_name} failed: {exc}") from exc
    return target


def convert_source_to_pdf(
    blob: Blob,
    workdir: Path,
    timeout: float = libreoffice.DEFAULT_TIMEOUT_S,
) -> Path | None:
    """Convert an approved non-PDF ``blob`` to a PDF inside ``workdir``.

    Returns the converted PDF path (inside the caller-owned ``workdir``) or ``None`` for
    unsupported formats. Supported LibreOffice formats raise a clear ``RuntimeError`` when
    LibreOffice is missing or fails; images need only PyMuPDF.
    """
    fmt = _format_for(blob)
    if fmt is None:
        return None
    kind, ext = fmt
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    # Fixed ASCII name: the user-supplied source (URL, spaces, non-ASCII) never reaches soffice.
    source = workdir / f"input{ext}"
    source.write_bytes(blob.as_bytes())
    display_name = _display_name(blob, ext)
    if kind == "image":
        return _image_to_pdf(source, workdir / "input.pdf", display_name)
    return libreoffice.convert(source, "pdf", workdir, timeout=timeout, display_name=display_name)
