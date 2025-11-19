from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Optional
from io import BytesIO

try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    PdfReader = None  # type: ignore


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._chunks.append(text)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def _strip_html(html: str) -> str:
    parser = _HTMLStripper()
    parser.feed(html)
    return parser.get_text()


def _extract_pdf(content: bytes) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf is required to extract text from PDF files.")
    reader = PdfReader(BytesIO(content))
    texts: list[str] = []
    for page in reader.pages:
        try:
            page_text: Optional[str] = page.extract_text()
        except Exception:
            page_text = None
        if page_text:
            texts.append(page_text.strip())
    return "\n".join(t for t in texts if t)


def _decode_bytes(data: bytes, encodings: Iterable[str] | None = None) -> str:
    attempts = list(encodings or ("utf-8", "latin-1"))
    for encoding in attempts:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def extract_text(filename: str, content: bytes) -> str:
    """
    Convert file bytes into plain text suitable for embedding.
    Supports basic HTML stripping, PDF extraction, and raw text fallbacks.
    """
    suffix = Path(filename.lower()).suffix
    if suffix == ".pdf":
        return _extract_pdf(content)
    text = _decode_bytes(content)
    if suffix in {".html", ".htm"}:
        return _strip_html(text)
    return text
