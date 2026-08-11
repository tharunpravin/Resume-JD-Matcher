"""
tests/test_preprocessor.py
--------------------------
Unit tests for text preprocessing and section detection.
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessor import clean_text, detect_sections

class TestCleanText:
    def test_url_removal(self):
        text = "Check my github at https://github.com/user and www.linkedin.com/in/user"
        cleaned = clean_text(text)
        assert "https://github.com/user" not in cleaned
        assert "www.linkedin.com/in/user" not in cleaned
        # Spaces might be collapsed differently depending on implementation
        assert "Check my github at" in cleaned
        assert "and" in cleaned

    def test_whitespace_collapsing(self):
        text = "This   has \t extra  spaces."
        assert clean_text(text) == "This has extra spaces."

    def test_page_break_stripping(self):
        text = "Page 1\x0cPage 2"
        assert clean_text(text) == "Page 1\nPage 2"

    def test_empty_input(self):
        assert clean_text("") == ""
        assert clean_text("   \n  \t ") == ""


class TestDetectSections:
    def test_correctly_identifies_headers(self):
        text = "SUMMARY\nI am a dev.\nEXPERIENCE:\nWorked at X.\nEDUCATION\nGot a degree."
        sections = detect_sections(text)
        assert "summary" in sections
        assert "experience" in sections
        assert "education" in sections
        assert "I am a dev." in sections["summary"]
        assert "Worked at X." in sections["experience"]
        assert "Got a degree." in sections["education"]

    def test_gracefully_handles_no_recognizeable_headers(self):
        text = "Just some text\nwith no clear headers\nthat match patterns."
        sections = detect_sections(text)
        assert "other" in sections
        assert "full" in sections
        assert "Just some text" in sections["other"]
        assert sections["full"] == text
