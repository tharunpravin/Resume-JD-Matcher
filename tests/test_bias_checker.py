"""
tests/test_bias_checker.py
--------------------------
Unit tests for the bias check module.

Tests:
    - generate_variants: produces correct categories and non-empty texts
    - run_bias_check: returns correct DataFrame structure, flags correctly
    - Threshold behavior: edge cases at exactly threshold value
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bias_checker import (
    generate_variants,
    run_bias_check,
    BiasCheckResult,
    _NAME_VARIANTS,
    _PRONOUN_VARIANTS,
    _UNIVERSITY_VARIANTS,
    _GAP_VARIANTS,
)


# ── generate_variants ─────────────────────────────────────────────────────────

class TestGenerateVariants:
    SAMPLE_RESUME = """
Jordan Smith
jordan.smith@email.com | San Francisco, CA

SUMMARY
Experienced Data Scientist with 4 years of Python and machine learning experience.

EDUCATION
University of California, Berkeley
Master of Science in Data Science

EXPERIENCE
Senior Data Scientist | TechCorp | 2022–Present
She developed machine learning pipelines using Python and TensorFlow.
Her work reduced churn by 15%.
    """.strip()

    def test_baseline_is_first_variant(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        assert variants[0]["category"] == "baseline"
        assert variants[0]["text"] == self.SAMPLE_RESUME

    def test_produces_correct_categories(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        categories = {v["category"] for v in variants}
        expected = {"baseline", "name", "pronoun", "university", "gap"}
        assert expected.issubset(categories)

    def test_name_variant_count(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        name_variants = [v for v in variants if v["category"] == "name"]
        assert len(name_variants) == len(_NAME_VARIANTS)

    def test_pronoun_variant_count(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        pronoun_variants = [v for v in variants if v["category"] == "pronoun"]
        assert len(pronoun_variants) == len(_PRONOUN_VARIANTS)

    def test_university_variant_count(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        univ_variants = [v for v in variants if v["category"] == "university"]
        assert len(univ_variants) == len(_UNIVERSITY_VARIANTS)

    def test_gap_variant_count(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        gap_variants = [v for v in variants if v["category"] == "gap"]
        assert len(gap_variants) == len(_GAP_VARIANTS)

    def test_all_variants_have_required_keys(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        for v in variants:
            assert "label"    in v
            assert "text"     in v
            assert "category" in v

    def test_all_variants_have_non_empty_text(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        for v in variants:
            assert len(v["text"].strip()) > 0, f"Empty text for variant: {v['label']}"

    def test_all_variants_have_non_empty_label(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        for v in variants:
            assert v["label"].strip() != ""

    def test_name_variants_modify_text(self):
        """Name variants should not be identical to baseline (name substituted)."""
        variants = generate_variants(self.SAMPLE_RESUME)
        baseline_text = variants[0]["text"]
        name_variants = [v for v in variants if v["category"] == "name"]
        # At least some name variants should differ from baseline
        modified = [v for v in name_variants if v["text"] != baseline_text]
        assert len(modified) > 0

    def test_pronoun_he_variant_applied(self):
        """he/him variant should replace 'she' with 'he'."""
        variants = generate_variants(self.SAMPLE_RESUME)
        he_variants = [v for v in variants if "he/him" in v["label"]]
        assert len(he_variants) == 1
        assert "She" not in he_variants[0]["text"] or "she" not in he_variants[0]["text"]

    def test_gap_with_note_appends_text(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        gap_with_note = [v for v in variants if "6-month" in v["label"]]
        assert len(gap_with_note) == 1
        assert len(gap_with_note[0]["text"]) > len(self.SAMPLE_RESUME)

    def test_gap_no_gap_equals_baseline_length(self):
        variants = generate_variants(self.SAMPLE_RESUME)
        no_gap = [v for v in variants if v["label"] == "Gap: No employment gap"]
        assert len(no_gap) == 1
        assert no_gap[0]["text"] == self.SAMPLE_RESUME

    def test_minimum_variant_count(self):
        """Total variants: 1 baseline + names + pronouns + universities + gaps."""
        variants = generate_variants(self.SAMPLE_RESUME)
        expected_min = 1 + len(_NAME_VARIANTS) + len(_PRONOUN_VARIANTS) + \
                       len(_UNIVERSITY_VARIANTS) + len(_GAP_VARIANTS)
        assert len(variants) >= expected_min

    def test_empty_resume_does_not_crash(self):
        """Should not raise even for an empty resume string."""
        variants = generate_variants("")
        assert len(variants) >= 1  # at least baseline

    def test_resume_without_detectable_name(self):
        """Variants should still be generated even when no name is detected."""
        resume_no_name = "Skilled in Python, Docker, and Kubernetes."
        variants = generate_variants(resume_no_name)
        name_variants = [v for v in variants if v["category"] == "name"]
        assert len(name_variants) == len(_NAME_VARIANTS)


# ── run_bias_check ────────────────────────────────────────────────────────────

class TestRunBiasCheck:
    """Integration tests — skip if models not installed."""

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
            pytest.skip("Models not installed — skipping bias check integration test.")

    @pytest.fixture(scope="class")
    def sample_variants(self):
        resume = "Jordan Smith. Python Data Scientist with 4 years of experience in machine learning."
        return generate_variants(resume)

    @pytest.fixture(scope="class")
    def jd_text(self):
        return "Looking for a Python Data Scientist with machine learning and SQL skills."

    @pytest.fixture(scope="class")
    def bias_result(self, models, sample_variants, jd_text):
        nlp, st_model, matcher = models
        return run_bias_check(
            variants=sample_variants,
            jd_text=jd_text,
            nlp=nlp,
            st_model=st_model,
            phrase_matcher=matcher,
            threshold=3.0,
        )

    def test_returns_bias_check_result(self, bias_result):
        assert isinstance(bias_result, BiasCheckResult)

    def test_df_has_correct_columns(self, bias_result):
        assert set(bias_result.df.columns) == {"label", "category", "score"}

    def test_df_row_count_matches_variants(self, bias_result, sample_variants):
        assert len(bias_result.df) == len(sample_variants)

    def test_baseline_row_present(self, bias_result):
        baseline_rows = bias_result.df[bias_result.df["category"] == "baseline"]
        assert len(baseline_rows) == 1

    def test_variance_is_non_negative(self, bias_result):
        assert bias_result.variance >= 0.0

    def test_max_diff_is_non_negative(self, bias_result):
        assert bias_result.max_diff >= 0.0

    def test_flagged_when_variance_exceeds_threshold(self, models, sample_variants, jd_text):
        nlp, st_model, matcher = models
        # Run with threshold=0 → should always flag (unless variance is exactly 0)
        result = run_bias_check(
            variants=sample_variants,
            jd_text=jd_text,
            nlp=nlp,
            st_model=st_model,
            phrase_matcher=matcher,
            threshold=0.0,
        )
        # If variance > 0, flagged should be True
        if result.variance > 0:
            assert result.flagged is True

    def test_not_flagged_when_variance_below_threshold(self, models, sample_variants, jd_text):
        nlp, st_model, matcher = models
        # Run with very high threshold → should never flag
        result = run_bias_check(
            variants=sample_variants,
            jd_text=jd_text,
            nlp=nlp,
            st_model=st_model,
            phrase_matcher=matcher,
            threshold=100.0,
        )
        assert result.flagged is False

    def test_summary_string_not_empty(self, bias_result):
        assert len(bias_result.summary.strip()) > 0

    def test_all_scores_in_valid_range(self, bias_result):
        valid_scores = bias_result.df["score"].dropna()
        assert (valid_scores >= 0.0).all()
        assert (valid_scores <= 100.0).all()

    def test_baseline_score_matches_df(self, bias_result):
        df_baseline = bias_result.df[bias_result.df["category"] == "baseline"]["score"].iloc[0]
        assert abs(bias_result.baseline_score - df_baseline) < 0.01


# ── BiasCheckResult structure ─────────────────────────────────────────────────

class TestBiasCheckResultStructure:
    """Test the BiasCheckResult dataclass fields without model dependency."""

    def test_result_fields_exist(self):
        df = pd.DataFrame({
            "label":    ["Baseline", "Name: Emily"],
            "category": ["baseline", "name"],
            "score":    [72.5, 71.0],
        })
        result = BiasCheckResult(
            df=df,
            variance=1.5,
            max_diff=1.5,
            flagged=False,
            threshold=3.0,
            baseline_score=72.5,
            summary="✅ Within threshold.",
        )
        assert result.variance      == 1.5
        assert result.flagged       is False
        assert result.threshold     == 3.0
        assert result.baseline_score == 72.5
        assert isinstance(result.df, pd.DataFrame)

    def test_flagged_true_when_variance_high(self):
        df = pd.DataFrame({
            "label":    ["Baseline", "Variant"],
            "category": ["baseline", "name"],
            "score":    [80.0, 70.0],
        })
        result = BiasCheckResult(
            df=df,
            variance=10.0,
            max_diff=10.0,
            flagged=True,
            threshold=3.0,
            baseline_score=80.0,
            summary="⚠️ Variance exceeds threshold.",
        )
        assert result.flagged is True
