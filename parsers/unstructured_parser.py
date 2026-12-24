from __future__ import annotations

import base64
import datetime as dt
import os
import tempfile
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

if TYPE_CHECKING:
    from cat.core_plugins.base_plugin.parsers.pdf_streaming import PdfStreamingOptions

# Formats whose magic bytes resolve to application/zip rather than the real type.
# We force the correct content_type so unstructured picks the right partitioner.
# Only formats unstructured can partition: ODP/ODS/ODG have no partitioner there
# (ODP is converted to PPTX by LibreOfficeConversionParser, ODS goes to OdsParser).
_EXT_TO_MIME: dict[str, str] = {
    ".docx":  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx":  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx":  "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".odt":   "application/vnd.oasis.opendocument.text",
}
_MIME_TO_EXT: dict[str, str] = {mime: ext for ext, mime in _EXT_TO_MIME.items()}
_PDF_MIME = "application/pdf"


def _last_modified(path: str) -> str | None:
    """Same timestamp format unstructured uses, so a batch matches a whole-file run."""
    if not os.path.isfile(path):
        return None
    return dt.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%dT%H:%M:%S%z")


class _DocumentMetadata:
    """Expose a LangChain Document metadata dict as an unstructured metadata object."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    @property
    def languages(self) -> Any:
        return self._data.get("languages")

    @languages.setter
    def languages(self, value: Any) -> None:
        self._data["languages"] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)


class _DocumentElement:
    """Expose a LangChain Document as an unstructured element for ``apply_lang_metadata``."""

    def __init__(self, document: Document) -> None:
        self.text = document.page_content
        self.metadata = _DocumentMetadata(document.metadata)


class UnstructuredParser(BaseBlobParser):
    """General-purpose parser backed by ``unstructured.partition.auto.partition``.

    Passes ``content_type`` explicitly for ZIP-based formats so that
    libmagic mis-detection (returning ``application/zip``) does not prevent
    the correct partitioner from being selected. The blob MIME type wins over the
    source extension: the source may be a URL without extension, or the name of the
    original file when the bytes were converted (e.g. ``deck.odp`` holding PPTX bytes).

    PDFs are partitioned in page batches of at most ``pages_per_batch`` pages, with at
    most ``max_in_flight`` batches in flight at once (``ThreadPoolExecutor``). Each
    batch opens its own reader, so a huge PDF never loads every page/image at once.
    The per-batch elements are concatenated in page order and their metadata normalized
    (``last_modified``, ``file_directory``, language detection) so the result equals a
    single whole-file run. Non-PDF formats still use one partition call.
    """

    def __init__(
        self,
        *,
        pages_per_batch: int = 1,
        max_in_flight: int = 4,
        **partition_kwargs: Any,
    ) -> None:
        self._partition_kwargs = partition_kwargs
        self._pages_per_batch = max(1, int(pages_per_batch))
        self._max_in_flight = max(1, int(max_in_flight))

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        try:
            from unstructured.partition.auto import partition
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "unstructured is required: install the `unstructured[all-docs]` "
                "dependency declared in pyproject.toml."
            ) from exc

        source_suffix = os.path.splitext(blob.source or "")[1].lower()
        forced_mime = blob.mimetype if blob.mimetype in _MIME_TO_EXT else _EXT_TO_MIME.get(source_suffix)
        suffix = _MIME_TO_EXT[forced_mime] if forced_mime else source_suffix
        temp_path: str | None = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                temp_path = tmp.name
                tmp.write(blob.as_bytes())

            kwargs: dict[str, Any] = dict(self._partition_kwargs)
            # Force content_type for ZIP-based formats to bypass libmagic mis-detection
            if forced_mime:
                kwargs["content_type"] = forced_mime
            # Always pass the original filename so unstructured adds correct metadata
            kwargs.setdefault("metadata_filename", blob.source or temp_path)

            if self._is_pdf(blob, source_suffix, forced_mime):
                elements = self._partition_pdf(partition, temp_path, kwargs)
            else:
                elements = partition(filename=temp_path, **kwargs)

            is_presentation = forced_mime == _EXT_TO_MIME[".pptx"]
            for element in elements:
                metadata = element.metadata.to_dict() if hasattr(element.metadata, "to_dict") else {}
                # Presentations (PPTX, and PPT / ODP after conversion): unstructured numbers the
                # slides as pages; expose it as ``slide`` too, which the chunkers keep per chunk.
                if is_presentation and "page_number" in metadata:
                    metadata["slide"] = metadata["page_number"]
                text = getattr(element, "text", None)
                if not isinstance(text, str):
                    try:
                        text = str(element)
                    except TypeError:
                        text = ""
                    if not isinstance(text, str):
                        text = ""
                yield Document(page_content=text, metadata=metadata)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _is_pdf(self, blob: Blob, source_suffix: str, forced_mime: str | None) -> bool:
        if forced_mime == _PDF_MIME:
            return True
        if (blob.mimetype or "").lower() == _PDF_MIME:
            return True
        return source_suffix == ".pdf"

    def pdf_streaming_options(self) -> PdfStreamingOptions:
        """Expose the options used by the core PDF page-streaming protocol.

        ``mode="page"`` keeps the per-page Documents unchanged: unlike ``PyMuPDFParser``,
        ``UnstructuredParser`` yields one Document per element (not one joined Document), so
        reconstruction is the ordered concatenation of the per-page Documents.
        """
        from cat.core_plugins.base_plugin.parsers.pdf_streaming import PdfStreamingOptions

        return PdfStreamingOptions(
            mode="page",
            password=self._partition_kwargs.get("password"),
            max_in_flight=self._max_in_flight,
        )

    def parse_pdf_page(
        self, page_pdf: bytes, page_index: int, metadata: dict[str, Any]
    ) -> tuple[list[Document], list[dict]]:
        """Parse one one-page PDF into its text Documents and image records.

        Runs ``partition`` on the one-page PDF with the parser's configured options and
        ``starting_page_number=page_index + 1``. Text Documents keep the element order and
        metadata (with the transient ``image_base64`` payload removed); each image element
        yields an image record with decoded bytes, MIME type and metadata. No state is kept
        between pages and no batch thread pool is used.
        """
        try:
            from unstructured.partition.auto import partition
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "unstructured is required: install the `unstructured[all-docs]` "
                "dependency declared in pyproject.toml."
            ) from exc

        kwargs: dict[str, Any] = dict(self._partition_kwargs)
        kwargs["starting_page_number"] = page_index + 1
        source = metadata.get("source") if isinstance(metadata, dict) else None
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                temp_path = tmp.name
                tmp.write(page_pdf)
            kwargs.setdefault("metadata_filename", source or temp_path)
            elements = partition(filename=temp_path, **kwargs)
            return self._elements_to_page_output(elements)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def _elements_to_page_output(elements: list[Any]) -> tuple[list[Document], list[dict]]:
        """Convert one page's unstructured elements into text Documents and image records."""
        documents: list[Document] = []
        images: list[dict] = []
        for element in elements:
            metadata = element.metadata.to_dict() if hasattr(element.metadata, "to_dict") else {}
            metadata = dict(metadata)
            image_base64 = metadata.pop("image_base64", None)
            if image_base64:
                images.append({
                    "image_bytes": base64.b64decode(image_base64),
                    "image_mime_type": metadata.get("image_mime_type", "image/jpeg"),
                    "metadata": dict(metadata),
                })
            text = getattr(element, "text", None)
            if not isinstance(text, str):
                try:
                    text = str(element)
                except TypeError:
                    text = ""
                if not isinstance(text, str):
                    text = ""
            documents.append(Document(page_content=text, metadata=metadata))
        return documents, images

    def finalize_pdf_documents(self, documents: list[Document]) -> list[Document]:
        """Apply whole-document language normalization to the collected per-page Documents.

        Per-page parsing detects languages from a single page. Call this once after collecting
        the text Documents of every page (todo 4) to run the same whole-document
        ``apply_lang_metadata``/``_normalize_languages`` logic as ``_partition_pdf``, so the
        language metadata matches a single whole-file run. Returns a new list of Documents.
        """
        if not documents:
            return []
        from unstructured.partition.common.lang import apply_lang_metadata

        elements = [_DocumentElement(document) for document in documents]
        normalized = self._normalize_languages(
            elements, apply_lang_metadata, self._partition_kwargs.get("languages")
        )
        return [
            Document(page_content=element.text, metadata=element.metadata.to_dict())
            for element in normalized
        ]

    def _partition_pdf(
        self,
        partition: Callable[..., list[Any]],
        temp_path: str,
        kwargs: dict[str, Any],
    ) -> list[Any]:
        """Partition the PDF in bounded page batches and re-join the elements in order."""
        from unstructured.partition.common.lang import apply_lang_metadata

        page_count = self._pdf_page_count(temp_path, kwargs.get("password"))
        if page_count is None or page_count <= self._pages_per_batch:
            # A single batch, or an unreadable/encrypted PDF: keep the old whole-file call.
            return partition(filename=temp_path, **kwargs)

        last_modified = kwargs.get("metadata_last_modified") or _last_modified(temp_path)
        base_page = int(kwargs.get("starting_page_number", 1))
        directory = os.path.dirname(temp_path)
        batches = [
            (start, min(start + self._pages_per_batch, page_count))
            for start in range(0, page_count, self._pages_per_batch)
        ]

        def run(batch: tuple[int, int]) -> list[Any]:
            start, stop = batch
            batch_kwargs = dict(kwargs)
            if last_modified:
                batch_kwargs["metadata_last_modified"] = last_modified
            batch_kwargs["starting_page_number"] = base_page + start
            return self._partition_page_range(partition, temp_path, start, stop, directory, batch_kwargs)

        elements: list[Any] = []
        with ThreadPoolExecutor(max_workers=self._max_in_flight) as pool:
            in_flight: deque[Future[list[Any]]] = deque()
            next_batch = 0

            while next_batch < len(batches) and len(in_flight) < self._max_in_flight:
                in_flight.append(pool.submit(run, batches[next_batch]))
                next_batch += 1

            while in_flight:
                elements.extend(in_flight.popleft().result())
                if next_batch < len(batches):
                    in_flight.append(pool.submit(run, batches[next_batch]))
                    next_batch += 1

        return self._normalize_languages(elements, apply_lang_metadata, kwargs.get("languages"))

    @staticmethod
    def _partition_page_range(
        partition: Callable[..., list[Any]],
        source_path: str,
        start: int,
        stop: int,
        directory: str,
        kwargs: dict[str, Any],
    ) -> list[Any]:
        """Partition one page range from its own reader, so concurrent batches never share one."""
        from pypdf import PdfReader, PdfWriter

        password = kwargs.get("password")
        reader = PdfReader(source_path, password=password) if password else PdfReader(source_path)
        writer = PdfWriter()
        for page_index in range(start, stop):
            writer.add_page(reader.pages[page_index])

        batch_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", dir=directory) as tmp:
                batch_path = tmp.name
            with open(batch_path, "wb") as handle:
                writer.write(handle)
            return partition(filename=batch_path, **kwargs)
        finally:
            if batch_path and os.path.exists(batch_path):
                os.unlink(batch_path)

    @staticmethod
    def _pdf_page_count(path: str, password: str | None = None) -> int | None:
        """Page count via ``pypdf`` (guaranteed by ``unstructured[all-docs]``), or ``None``.

        ``None`` means "cannot split safely" (missing pypdf, encrypted without/with a wrong
        password, corrupt file): the caller then falls back to one whole-file partition.
        """
        try:
            from pypdf import PdfReader
            from pypdf.errors import PyPdfError
        except ImportError:  # pragma: no cover - always present with unstructured[all-docs]
            return None
        try:
            reader = PdfReader(path, password=password) if password else PdfReader(path)
            return len(reader.pages)
        except (PyPdfError, OSError, ValueError):
            return None

    @staticmethod
    def _normalize_languages(
        elements: list[Any],
        apply_lang_metadata: Callable[..., Iterator[Any]],
        languages: Any,
    ) -> list[Any]:
        """Recompute languages over the whole document when per-batch detection disagrees.

        unstructured auto-detects language from the text it sees in a single call. Page
        batches see less text, so their ``languages`` can differ page by page; the whole-
        file run detects over all elements. When batches disagree, re-detect over the
        merged elements and let ``detect_language_per_element``/explicit languages win.
        """
        if not elements or languages not in (None, [], ["auto"]):
            return elements
        observed = {tuple(element.metadata.languages or ()) for element in elements}
        if len(observed) <= 1:
            return elements
        return list(apply_lang_metadata(elements=elements, languages=languages or None))
