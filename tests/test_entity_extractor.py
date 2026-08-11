"""
tests/test_entity_extractor.py
------------------------------
Unit tests for skill extraction and taxonomy loading.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.entity_extractor import extract_skills, load_skills_taxonomy

class TestExtractSkills:
    def test_case_insensitive_and_no_duplicates(self):
        # Mock spaCy doc and matcher
        text = "Python python PYTHON Docker"
        nlp = MagicMock()
        doc_mock = MagicMock()
        nlp.return_value = doc_mock
        
        matcher = MagicMock()
        
        # Matches format: (match_id, start, end)
        matcher.return_value = [
            (1, 0, 1), # Python
            (1, 1, 2), # python
            (1, 2, 3), # PYTHON
            (2, 3, 4), # Docker
        ]
        
        def getitem_side_effect(key):
            if isinstance(key, slice):
                span_mock = MagicMock()
                if key.start == 0:
                    span_mock.text = "Python"
                elif key.start == 1:
                    span_mock.text = "python"
                elif key.start == 2:
                    span_mock.text = "PYTHON"
                elif key.start == 3:
                    span_mock.text = "Docker"
                return span_mock
            return MagicMock()
            
        doc_mock.__getitem__.side_effect = getitem_side_effect
        
        skills = extract_skills(text, nlp, matcher)
        assert len(skills) == 2
        assert "Python" in skills
        assert "Docker" in skills


class TestLoadSkillsTaxonomy:
    def test_flat_list(self, tmp_path):
        tax_file = tmp_path / "tax.json"
        tax_file.write_text(json.dumps(["Python", "Java", "Python"]))
        
        skills = load_skills_taxonomy(tax_file)
        assert len(skills) == 2
        assert "Python" in skills
        assert "Java" in skills

    def test_dict_of_lists(self, tmp_path):
        tax_file = tmp_path / "tax.json"
        tax_file.write_text(json.dumps({
            "lang": ["Python", "Java"],
            "tool": ["Docker"]
        }))
        
        skills = load_skills_taxonomy(tax_file)
        assert len(skills) == 3
        assert set(skills) == {"Python", "Java", "Docker"}
