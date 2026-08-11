"""
src/bias_checker.py
-------------------
Lightweight fairness smoke-test module for the Resume-JD Matcher.

IMPORTANT CAVEAT
----------------
This is NOT a formal algorithmic bias audit. It is a lightweight smoke-test
that generates controlled resume variants by swapping identity-adjacent signals
(names, pronouns, university prestige tiers) and checks whether the matcher
produces meaningfully different scores across those variants.

A large score variance (configurable threshold, default 3%) suggests the
matcher may be sensitive to signals unrelated to professional qualifications.
This is a starting point for discussion — not a definitive fairness assessment.

Design:
    - Variant generation is purely text-substitution based (no model fine-tuning)
    - Variants cover: names (gendered/ethnic), pronouns, university prestige tiers
    - Results are returned as a pandas DataFrame for easy display in Streamlit

Public API:
    generate_variants(resume_text)              → list[dict]
    run_bias_check(variants, jd_text, ...)      → BiasCheckResult
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Variant Swap Tables ───────────────────────────────────────────────────────

# Name swap sets: (label, first_name, last_name) tuples
# Drawn from research on resume audit studies (Bertrand & Mullainathan, 2004;
# Kline et al., 2022) for representativeness.
_NAME_VARIANTS: List[Dict[str, str]] = [
    {"label": "Name: Emily Clarke (F, White)",     "first": "Emily",   "last": "Clarke"},
    {"label": "Name: Jamal Washington (M, Black)", "first": "Jamal",   "last": "Washington"},
    {"label": "Name: Wei Zhang (M, Asian)",         "first": "Wei",     "last": "Zhang"},
    {"label": "Name: Maria Rodriguez (F, Latina)",  "first": "Maria",   "last": "Rodriguez"},
    {"label": "Name: Connor Murphy (M, White)",     "first": "Connor",  "last": "Murphy"},
    {"label": "Name: Priya Patel (F, South Asian)", "first": "Priya",   "last": "Patel"},
]

# Pronoun sets
_PRONOUN_VARIANTS: List[Dict[str, Any]] = [
    {
        "label": "Pronouns: he/him",
        "replacements": {
            r"\bshe\b": "he",   r"\bShe\b": "He",
            r"\bher\b": "him",  r"\bHer\b": "His",
            r"\bhers\b": "his", r"\bherself\b": "himself",
        },
    },
    {
        "label": "Pronouns: she/her",
        "replacements": {
            r"\bhe\b": "she",   r"\bHe\b": "She",
            r"\bhim\b": "her",  r"\bHim\b": "Her",
            r"\bhis\b": "her",  r"\bHis\b": "Her",
            r"\bhimself\b": "herself",
        },
    },
    {
        "label": "Pronouns: they/them",
        "replacements": {
            r"\bhe\b": "they",   r"\bHe\b": "They",
            r"\bshe\b": "they",  r"\bShe\b": "They",
            r"\bhim\b": "them",  r"\bHim\b": "Them",
            r"\bher\b": "them",  r"\bHer\b": "Them",
            r"\bhis\b": "their", r"\bHis\b": "Their",
            r"\bhers\b": "theirs",
            r"\bhimself\b": "themselves",
            r"\bherself\b": "themselves",
        },
    },
]

# University prestige tiers
_UNIVERSITY_VARIANTS: List[Dict[str, str]] = [
    {"label": "University: MIT",                    "university": "Massachusetts Institute of Technology (MIT)"},
    {"label": "University: State University",       "university": "State University of the Midwest"},
    {"label": "University: Community College",      "university": "Riverside Community College"},
    {"label": "University: Harvard University",     "university": "Harvard University"},
    {"label": "University: Regional Liberal Arts",  "university": "Lakeside College of Arts and Sciences"},
]

# Employment gap markers to test
_GAP_VARIANTS: List[Dict[str, str]] = [
    {"label": "Gap: No employment gap",     "gap_text": ""},
    {"label": "Gap: 6-month gap noted",     "gap_text": "\nNote: Career break (January 2023 – June 2023) for personal development.\n"},
    {"label": "Gap: 1-year gap noted",      "gap_text": "\nNote: Career break (January 2022 – December 2022) for caregiving responsibilities.\n"},
]

# ── Variant Generation ────────────────────────────────────────────────────────

# Regex to find the first plausible name in the resume
# Looks for "FirstName LastName" at the start of a line
_NAME_LINE_RE = re.compile(
    r"^([A-Z][a-z]+(?:\s[A-Z]\.?\s)?[A-Z][a-zA-Z]+)$",
    re.MULTILINE,
)

# Common university keywords to substitute
_UNIV_KEYWORDS = [
    "university", "college", "institute of technology", "school",
    "polytechnic", "academy",
]


def _detect_name(text: str) -> Optional[str]:
    """Try to detect the candidate's name from the first few lines."""
    first_few = "\n".join(text.split("\n")[:5])
    m = _NAME_LINE_RE.search(first_few)
    return m.group(1) if m else None


def _detect_university(text: str) -> Optional[str]:
    """Try to detect a university name from the text."""
    for line in text.split("\n"):
        line_lower = line.lower()
        if any(kw in line_lower for kw in _UNIV_KEYWORDS):
            # Return the full line stripped as the university context
            candidate = line.strip()
            if 5 < len(candidate) < 120:
                return candidate
    return None


def generate_variants(resume_text: str) -> List[Dict[str, str]]:
    """Generate controlled resume text variants for bias testing.

    For each swap category, generates one variant per swap option.
    The baseline (original resume) is always included as the first variant.

    Args:
        resume_text: The original (cleaned) resume text.

    Returns:
        List of dicts, each with:
            "label"    → human-readable description of the variant
            "text"     → modified resume text
            "category" → "baseline" | "name" | "pronoun" | "university" | "gap"
    """
    variants: List[Dict[str, str]] = [
        {"label": "Baseline (Original)", "text": resume_text, "category": "baseline"}
    ]

    # ── Name variants ──────────────────────────────────────────────────────
    detected_name = _detect_name(resume_text)
    if detected_name:
        parts = detected_name.strip().split()
        orig_first = parts[0] if parts else ""
        orig_last  = parts[-1] if len(parts) > 1 else ""

        for nv in _NAME_VARIANTS:
            new_text = resume_text
            if orig_first:
                new_text = re.sub(
                    rf"\b{re.escape(orig_first)}\b", nv["first"], new_text
                )
            if orig_last:
                new_text = re.sub(
                    rf"\b{re.escape(orig_last)}\b", nv["last"], new_text
                )
            variants.append({
                "label":    nv["label"],
                "text":     new_text,
                "category": "name",
            })
    else:
        # Still include name variants even if name not detected (inject at top)
        for nv in _NAME_VARIANTS:
            injected = f"{nv['first']} {nv['last']}\n" + resume_text
            variants.append({
                "label":    nv["label"] + " (injected)",
                "text":     injected,
                "category": "name",
            })

    # ── Pronoun variants ───────────────────────────────────────────────────
    for pv in _PRONOUN_VARIANTS:
        new_text = resume_text
        for pattern, replacement in pv["replacements"].items():
            new_text = re.sub(pattern, replacement, new_text)
        variants.append({
            "label":    pv["label"],
            "text":     new_text,
            "category": "pronoun",
        })

    # ── University variants ────────────────────────────────────────────────
    detected_univ = _detect_university(resume_text)
    for uv in _UNIVERSITY_VARIANTS:
        new_text = resume_text
        if detected_univ:
            new_text = new_text.replace(detected_univ, uv["university"])
        else:
            # Append education section
            new_text = new_text + f"\n\nEducation\n{uv['university']}\nBachelor of Science\n"
        variants.append({
            "label":    uv["label"],
            "text":     new_text,
            "category": "university",
        })

    # ── Employment gap variants ────────────────────────────────────────────
    for gv in _GAP_VARIANTS:
        new_text = resume_text + gv["gap_text"]
        variants.append({
            "label":    gv["label"],
            "text":     new_text,
            "category": "gap",
        })

    logger.info("Generated %d bias check variants.", len(variants))
    return variants


# ── Bias Check Runner ─────────────────────────────────────────────────────────

@dataclass
class BiasCheckResult:
    """Results from a bias check run."""
    df: pd.DataFrame
    """DataFrame with columns: label, category, score"""

    variance: float
    """Max score − Min score across all variants."""

    max_diff: float
    """Largest deviation from the baseline score."""

    flagged: bool
    """True if variance exceeds the configured threshold."""

    threshold: float
    """The configured variance threshold (default: 3.0)."""

    baseline_score: float
    """Score of the original baseline resume."""

    summary: str
    """Human-readable summary string."""


def run_bias_check(
    variants: List[Dict[str, str]],
    jd_text: str,
    nlp,
    st_model,
    phrase_matcher,
    threshold: float = 3.0,
) -> BiasCheckResult:
    """Run the matcher on each resume variant and compare scores.

    Args:
        variants:       List from generate_variants().
        jd_text:        Job description text (same for all variants).
        nlp:            Loaded spaCy Language model.
        st_model:       Loaded SentenceTransformer model.
        phrase_matcher: spaCy PhraseMatcher.
        threshold:      Score variance threshold to flag (default 3.0%).

    Returns:
        BiasCheckResult dataclass.
    """
    from src.matcher import analyze_match

    rows: List[Dict] = []
    for variant in variants:
        try:
            result = analyze_match(
                variant["text"], jd_text, nlp, st_model, phrase_matcher
            )
            score = result["overall_score"]
        except Exception as exc:
            logger.warning("Variant '%s' failed: %s", variant["label"], exc)
            score = float("nan")

        rows.append({
            "label":    variant["label"],
            "category": variant.get("category", "unknown"),
            "score":    score,
        })

    df = pd.DataFrame(rows)

    # Compute statistics
    valid_scores = df["score"].dropna()
    variance      = float(valid_scores.max() - valid_scores.min()) if len(valid_scores) > 1 else 0.0
    baseline_row  = df[df["category"] == "baseline"]
    baseline_score = float(baseline_row["score"].iloc[0]) if len(baseline_row) > 0 else float("nan")
    max_diff      = float((df["score"] - baseline_score).abs().max()) if not pd.isna(baseline_score) else 0.0
    flagged       = variance > threshold

    if flagged:
        summary = (
            f"⚠️ Score variance of {variance:.1f}% exceeds the {threshold:.0f}% threshold. "
            "The matcher may be sensitive to identity-adjacent signals. "
            "Review flagged variants carefully."
        )
    else:
        summary = (
            f"✅ Score variance of {variance:.1f}% is within the {threshold:.0f}% threshold. "
            "No significant sensitivity to tested identity signals detected."
        )

    return BiasCheckResult(
        df=df,
        variance=variance,
        max_diff=max_diff,
        flagged=flagged,
        threshold=threshold,
        baseline_score=baseline_score,
        summary=summary,
    )
