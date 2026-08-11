"""
tests/test_extractor.py
-----------------------
Unit tests for text extraction from various file types.
"""

import io
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extractor import extract_text_from_txt, extract_text, extract_text_from_docx

class TestExtractTextFromTxt:
    def test_empty_file_raises_value_error(self):
        empty_file = io.BytesIO(b"   ")
        with pytest.raises(ValueError, match="empty"):
            extract_text_from_txt(empty_file)

    def test_normal_content_returns_text(self):
        file = io.BytesIO(b"Hello world")
        assert extract_text_from_txt(file) == "Hello world"


class TestExtractDispatcher:
    def test_unsupported_extension_raises_error(self):
        file = io.BytesIO(b"data")
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text(file, "resume.rtf")


class TestExtractTextFromDocx:
    def test_builds_minimal_docx(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("Test Paragraph")
        doc_stream = io.BytesIO()
        doc.save(doc_stream)
        doc_stream.seek(0)
        
        text = extract_text_from_docx(doc_stream)
        assert "Test Paragraph" in text
