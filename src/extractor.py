"""
src/extractor.py
-----------------
Text extraction utilities for PDF, DOCX, and TXT files.

Supports:
    - PDF  → pdfplumber
    - DOCX → python-docx
    - TXT  → plain read

All functions accept either a file path (str/Path) or a file-like object
(e.g., Streamlit UploadedFile), making them easy to test and reuse.
"""

import io
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

# ── PDF ──────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(file: Union[str, Path, io.IOBase]) -> str:
    """Extract plain text from a PDF file using pdfplumber.

    Args:
        file: A file path (str or Path) or a file-like object (bytes/binary).

    Returns:
        Concatenated text from all pages, separated by newlines.

    Raises:
        ValueError: If the file is empty or no text could be extracted.
        RuntimeError: If pdfplumber encounters a parsing error.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError("pdfplumber is required for PDF extraction. "
                          "Run: pip install pdfplumber") from exc

    # pdfplumber accepts file paths and file-like objects directly
    try:
        with pdfplumber.open(file) as pdf:
            pages_text = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
        text = "\n".join(pages_text)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse PDF: {exc}") from exc

    if not text.strip():
        raise ValueError(
            "No text could be extracted from the PDF. "
            "The file may be image-based (scanned) or password-protected."
        )
    return text


# ── DOCX ─────────────────────────────────────────────────────────────────────

def extract_text_from_docx(file: Union[str, Path, io.IOBase]) -> str:
    """Extract plain text from a DOCX file using python-docx.

    Args:
        file: A file path (str or Path) or a file-like object.

    Returns:
        Paragraph text joined by newlines.

    Raises:
        ValueError: If the document contains no readable text.
        RuntimeError: If python-docx cannot open the file.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("python-docx is required for DOCX extraction. "
                          "Run: pip install python-docx") from exc

    try:
        doc = Document(file)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also pull text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text.strip())
    except Exception as exc:
        raise RuntimeError(f"Failed to parse DOCX: {exc}") from exc

    text = "\n".join(paragraphs)
    if not text.strip():
        raise ValueError(
            "No text could be extracted from the DOCX file. "
            "The document may be empty or use unsupported formatting."
        )
    return text


# ── TXT ──────────────────────────────────────────────────────────────────────

def extract_text_from_txt(file: Union[str, Path, io.IOBase]) -> str:
    """Extract plain text from a TXT file.

    Args:
        file: A file path (str or Path) or a file-like object.

    Returns:
        Raw text content.

    Raises:
        ValueError: If the file is empty.
    """
    try:
        if isinstance(file, (str, Path)):
            text = Path(file).read_text(encoding="utf-8", errors="replace")
        else:
            raw = file.read()
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    except Exception as exc:
        raise RuntimeError(f"Failed to read TXT file: {exc}") from exc

    if not text.strip():
        raise ValueError("The uploaded text file appears to be empty.")
    return text


# ── Dispatcher ────────────────────────────────────────────────────────────────

def extract_text(file, filename: str) -> str:
    """Dispatch to the correct extractor based on file extension.

    Args:
        file:     A file-like object (e.g., Streamlit UploadedFile).
        filename: Original filename used to determine extension.

    Returns:
        Extracted plain text.

    Raises:
        ValueError: For unsupported file types.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file)
    elif ext == ".docx":
        return extract_text_from_docx(file)
    elif ext == ".txt":
        return extract_text_from_txt(file)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            "Please upload a .pdf, .docx, or .txt file."
        )
