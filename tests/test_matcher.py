"""
tests/test_matcher.py
---------------------
Unit tests for the core matching logic.

Tests:
    - compute_similarity: identical texts → ~100%, unrelated → low
    - compute_skill_overlap: correct matched/missing/extra sets
    - analyze_match: returns expected keys and sane score range
    - highlight_text: HTML output contains mark tags
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matcher import (
    compute_similarity,
    compute_skill_overlap,
    highlight_text,
)


# ── compute_similarity ────────────────────────────────────────────────────────

class TestComputeSimilarity:
    def test_identical_vectors_returns_100(self):
        """Identical vectors should yield 100% similarity."""
        vec = np.array([0.1, 0.5, -0.3, 0.8])
        score = compute_similarity(vec, vec)
        assert score == 100.0

    def test_orthogonal_vectors_returns_0(self):
        """Orthogonal vectors should yield ~0% similarity (clamped to 0)."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        score = compute_similarity(v1, v2)
        assert score == 0.0

    def test_opposite_vectors_clamped_to_0(self):
        """Opposite vectors (cosine = -1) should be clamped to 0."""
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        score = compute_similarity(v1, v2)
        assert score == 0.0

    def test_score_in_valid_range(self):
        """Score should always be in [0, 100]."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            v1 = rng.standard_normal(384)
            v2 = rng.standard_normal(384)
            score = compute_similarity(v1, v2)
            assert 0.0 <= score <= 100.0

    def test_returns_float(self):
        vec = np.ones(10)
        score = compute_similarity(vec, vec)
        assert isinstance(score, float)

    def test_2d_row_vectors(self):
        """Function should handle 2-D row vectors (shape [1, N])."""
        v1 = np.array([[0.5, 0.5, 0.5]])
        v2 = np.array([[0.5, 0.5, 0.5]])
        score = compute_similarity(v1, v2)
        assert score == 100.0


# ── compute_skill_overlap ─────────────────────────────────────────────────────

class TestComputeSkillOverlap:
    def test_perfect_overlap(self):
        skills = ["Python", "Docker", "SQL"]
        result = compute_skill_overlap(skills, skills)
        assert set(result["matched"]) == {"Python", "Docker", "SQL"}
        assert result["missing"] == []
        assert result["extra"]   == []
        assert result["skill_match_pct"] == 100.0

    def test_no_overlap(self):
        resume = ["Python", "Flask"]
        jd     = ["Java", "Spring"]
        result = compute_skill_overlap(resume, jd)
        assert result["matched"] == []
        assert set(result["missing"]) == {"Java", "Spring"}
        assert set(result["extra"])   == {"Python", "Flask"}
        assert result["skill_match_pct"] == 0.0

    def test_partial_overlap(self):
        resume = ["Python", "Docker", "React"]
        jd     = ["Python", "Docker", "Kubernetes"]
        result = compute_skill_overlap(resume, jd)
        assert set(result["matched"]) == {"Python", "Docker"}
        assert set(result["missing"]) == {"Kubernetes"}
        assert set(result["extra"])   == {"React"}
        assert result["jd_total"]     == 3
        assert abs(result["skill_match_pct"] - 66.67) < 0.5

    def test_case_insensitive(self):
        """Matching should be case-insensitive."""
        resume = ["python", "DOCKER"]
        jd     = ["Python", "Docker"]
        result = compute_skill_overlap(resume, jd)
        assert len(result["matched"]) == 2
        assert result["missing"] == []

    def test_empty_jd(self):
        result = compute_skill_overlap(["Python"], [])
        assert result["skill_match_pct"] == 0.0
        assert result["jd_total"] == 0

    def test_empty_resume(self):
        result = compute_skill_overlap([], ["Python", "SQL"])
        assert result["skill_match_pct"] == 0.0
        assert set(result["missing"]) == {"Python", "SQL"}

    def test_deduplication(self):
        """Duplicate skills should not inflate counts."""
        resume = ["Python", "Python", "python"]
        jd     = ["Python", "SQL"]
        result = compute_skill_overlap(resume, jd)
        assert result["resume_total"] == 1
        assert result["skill_match_pct"] == 50.0

    def test_result_keys(self):
        result = compute_skill_overlap(["Python"], ["Python", "SQL"])
        required_keys = {"matched", "missing", "extra", "jd_total",
                         "resume_total", "skill_match_pct"}
        assert required_keys.issubset(result.keys())


# ── highlight_text ────────────────────────────────────────────────────────────

class TestHighlightText:
    def test_basic_highlight(self):
        text   = "Experienced in Python and Docker."
        skills = ["Python", "Docker"]
        result = highlight_text(text, skills)
        assert "<mark" in result
        assert "Python" in result
        assert "Docker" in result

    def test_empty_skills_returns_html_escaped(self):
        """With no skills list the text is still HTML-escaped for safe rendering.
        Plain ASCII text is unchanged because html.escape() is a no-op for it.
        """
        text   = "Some text here."
        result = highlight_text(text, [])
        # Plain ASCII round-trips unchanged through html.escape
        assert result == text
        # A text with special chars should come back escaped, not raw
        dangerous = "<b>bold</b> & stuff"
        escaped_result = highlight_text(dangerous, [])
        assert "<b>" not in escaped_result
        assert "&lt;b&gt;" in escaped_result
        assert "&amp;" in escaped_result

    def test_case_insensitive_match(self):
        text   = "Worked with python and DOCKER."
        result = highlight_text(text, ["Python", "Docker"])
        # Both should be wrapped
        assert result.count("<mark") == 2

    def test_longer_phrases_matched_first(self):
        """'Machine Learning' should be highlighted as a unit, not just 'Learning'."""
        text   = "Experience in Machine Learning and Learning."
        result = highlight_text(text, ["Machine Learning", "Learning"])
        # 'Machine Learning' should appear as one highlighted chunk
        assert "Machine Learning</mark>" in result or ">Machine Learning<" in result

    def test_html_structure(self):
        text   = "Python developer."
        result = highlight_text(text, ["Python"])
        assert result.startswith('<mark') or '<mark' in result
        assert '</mark>' in result


# ── HTML escaping ─────────────────────────────────────────────────────────────

class TestHighlightTextEscaping:
    """Verify that literal HTML characters in source text are escaped so they
    cannot be rendered as real HTML or injected markup."""

    def test_script_tag_in_text_is_escaped(self):
        """<script> in the source text must NOT appear verbatim in the output."""
        text   = "<script>alert('xss')</script> Python developer"
        result = highlight_text(text, ["Python"])
        assert "<script>" not in result
        assert "&lt;script&gt;" in result
        # The skill highlight itself should still work
        assert "<mark" in result

    def test_bold_tag_in_text_is_escaped(self):
        """<b> tags from source docs should render as literal text."""
        text   = "Skilled in <b>Python</b> and Docker"
        result = highlight_text(text, ["Python", "Docker"])
        assert "<b>" not in result
        assert "&lt;b&gt;" in result
        # Skills should still be highlighted
        assert result.count("<mark") == 2

    def test_ampersand_in_text_is_escaped(self):
        """Bare & in source text must become &amp;."""
        text   = "Research & Development with Python"
        result = highlight_text(text, ["Python"])
        assert " & " not in result          # raw ampersand gone
        assert "&amp;" in result            # escaped version present
        assert "<mark" in result            # skill still highlighted

    def test_mixed_html_chars_all_escaped(self):
        """All three problem characters together: <, >, &."""
        text   = "Use <cfg> & Python > 3.8"
        result = highlight_text(text, ["Python"])
        assert "<cfg>"  not in result
        assert "&lt;cfg&gt;" in result
        assert "&amp;" in result
        assert "&gt;"  in result

    def test_mark_tags_are_not_double_escaped(self):
        """The <mark> spans inserted by the highlighter must stay as real HTML."""
        text   = "Python developer"
        result = highlight_text(text, ["Python"])
        # The opening <mark tag must be literal HTML, not &lt;mark
        assert "<mark" in result
        assert "&lt;mark" not in result

    def test_no_skills_with_html_chars(self):
        """Even with an empty skills list, HTML chars are escaped."""
        text   = "<h1>Resume</h1> & experience"
        result = highlight_text(text, [])
        assert "<h1>"  not in result
        assert "&lt;h1&gt;" in result
        assert "&amp;" in result


# ── analyze_match integration ─────────────────────────────────────────────────

class TestAnalyzeMatchIntegration:
    """Light integration test — uses real spaCy + sentence-transformer.
    Skipped if models are not installed (CI-friendly).
    """

    @pytest.fixture(scope="class")
    def models(self):
        try:
            import spacy
            from src.entity_extractor import load_skills_taxonomy, build_phrase_matcher
            from src.embedder import load_model as load_st

            nlp = spacy.load("en_core_web_sm")
            st_model = load_st("all-MiniLM-L6-v2")
            taxonomy = load_skills_taxonomy()
            matcher = build_phrase_matcher(nlp, taxonomy)
            return nlp, st_model, matcher
        except Exception:
            pytest.skip("Models not installed — skipping integration test.")

    def test_analyze_match_returns_expected_keys(self, models):
        from src.matcher import analyze_match

        nlp, st_model, matcher = models
        resume_text = "Experienced Python developer with skills in Docker and SQL."
        jd_text     = "Looking for Python and Docker skills. SQL experience a plus."

        result = analyze_match(resume_text, jd_text, nlp, st_model, matcher)

        required_keys = {
            "overall_score", "skill_overlap", "resume_skills", "jd_skills",
            "resume_entities", "jd_entities", "resume_sections",
            "section_scores", "resume_text_clean", "jd_text_clean",
        }
        assert required_keys.issubset(result.keys())

    def test_identical_texts_score_near_100(self, models):
        from src.matcher import analyze_match

        nlp, st_model, matcher = models
        text = "Python developer with machine learning experience using scikit-learn and Docker."
        result = analyze_match(text, text, nlp, st_model, matcher)
        assert result["overall_score"] >= 95.0

    def test_unrelated_texts_score_low(self, models):
        from src.matcher import analyze_match

        nlp, st_model, matcher = models
        resume = "Experienced pastry chef specializing in French cuisine and dessert artistry."
        jd     = "Looking for a senior software engineer with Python, AWS, and Kubernetes experience."
        result = analyze_match(resume, jd, nlp, st_model, matcher)
        # Should not be a high match
        assert result["overall_score"] < 50.0

    def test_score_in_valid_range(self, models):
        from src.matcher import analyze_match

        nlp, st_model, matcher = models
        result = analyze_match("Python engineer.", "Python developer.", nlp, st_model, matcher)
        assert 0.0 <= result["overall_score"] <= 100.0
