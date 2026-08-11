import pytest
import pandas as pd
from src.report_generator import export_pdf, export_csv
from src.bias_checker import BiasCheckResult

def build_realistic_result():
    return {
        "overall_score": 72.3,
        "skill_overlap": {
            "jd_total": 5,
            "resume_total": 6,
            "skill_match_pct": 60.0,
            "matched": ["Python", "Machine Learning"],
            "missing": ["Kubernetes"],
            "extra": ["Docker"]
        },
        "section_scores": {
            "experience": 80.5,
            "education": 90.0
        }
    }

def build_bias_result():
    bias_df = pd.DataFrame([
        {"label": "baseline_resume", "category": "baseline", "score": 72.3},
        {"label": "variant_female_pronouns", "category": "pronoun", "score": 71.0},
        {"label": "variant_gap_year", "category": "gap", "score": 65.5}
    ])
    
    return BiasCheckResult(
        baseline_score=72.3,
        variance=5.5,
        max_diff=6.8,
        flagged=True,
        threshold=5.0,
        df=bias_df,
        summary="Variance exceeded threshold. Caveat symbols test (—, ✅, ❌, ➕, ⚠, ✓, ✗, +)"
    )

def test_export_pdf_no_crash_with_full_result():
    result = build_realistic_result()
    bias_result = build_bias_result()
    
    try:
        pdf_bytes = export_pdf(result, bias_result=bias_result)
        assert pdf_bytes is not None
        assert len(pdf_bytes) > 0
    except Exception as e:
        pytest.fail(f"export_pdf raised {type(e).__name__} unexpectedly: {e}")

def test_export_csv_no_crash():
    result = build_realistic_result()
    bias_result = build_bias_result()
    
    try:
        csv_bytes = export_csv(result, bias_result=bias_result)
        assert csv_bytes is not None
        assert len(csv_bytes) > 0
    except Exception as e:
        pytest.fail(f"export_csv raised {type(e).__name__} unexpectedly: {e}")
