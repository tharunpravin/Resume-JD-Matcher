"""
src/matcher.py
--------------
Core matching logic: cosine similarity scoring + gap analysis.

This module is the central orchestrator of the NLP pipeline:
    1. Clean and segment input texts via preprocessor
    2. Extract skills and entities via entity_extractor
    3. Generate embeddings via embedder
    4. Compute cosine similarity
    5. Compute skill overlap (matched / missing / extra)
    6. Return a structured result dict ready for the Streamlit UI

Public API:
    compute_similarity(emb1, emb2)                      → float (0–100)
    compute_skill_overlap(resume_skills, jd_skills)     → dict
    analyze_match(resume_text, jd_text, nlp, st_model,
                  phrase_matcher)                       → dict
    highlight_text(text, skills)                        → str (HTML)
"""

import html
import logging
from typing import Dict, List, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ── Similarity ────────────────────────────────────────────────────────────────

def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors.

    Args:
        emb1: Embedding array (1-D or 2-D row vector).
        emb2: Embedding array (1-D or 2-D row vector).

    Returns:
        Similarity score in range [0.0, 100.0].
    """
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

    e1 = emb1.reshape(1, -1)
    e2 = emb2.reshape(1, -1)
    score = float(sk_cosine(e1, e2)[0][0])
    # Clamp to [0, 1] before scaling (cosine can be slightly negative)
    score = max(0.0, min(1.0, score))
    return round(score * 100, 2)


# ── Skill Overlap ─────────────────────────────────────────────────────────────

def compute_skill_overlap(
    resume_skills: List[str],
    jd_skills: List[str],
) -> Dict[str, List[str]]:
    """Compute matched, missing, and extra skills between resume and JD.

    Args:
        resume_skills: Skills extracted from the resume.
        jd_skills:     Skills extracted from the job description.

    Returns:
        Dict with keys:
            "matched" → skills present in both (sorted)
            "missing" → skills in JD but not in resume (sorted)
            "extra"   → skills in resume but not in JD (sorted)
            "jd_total"     → count of unique JD skills
            "resume_total" → count of unique resume skills
            "skill_match_pct" → matched / jd_total * 100 (float)
    """
    resume_set: Set[str] = {s.lower() for s in resume_skills}
    jd_set: Set[str]     = {s.lower() for s in jd_skills}

    # Build lookup from lowercase → original casing
    resume_lookup = {s.lower(): s for s in resume_skills}
    jd_lookup     = {s.lower(): s for s in jd_skills}

    matched_keys = resume_set & jd_set
    missing_keys = jd_set - resume_set
    extra_keys   = resume_set - jd_set

    matched = sorted([jd_lookup[k]     for k in matched_keys])
    missing = sorted([jd_lookup[k]     for k in missing_keys])
    extra   = sorted([resume_lookup[k] for k in extra_keys])

    jd_total = len(jd_set)
    skill_match_pct = (len(matched) / jd_total * 100) if jd_total > 0 else 0.0

    # Calculate category-level match stats for radar chart
    from src.entity_extractor import get_skill_categories
    skill_to_cat = get_skill_categories()
    
    category_match = {}
    for s in jd_set:
        cat = skill_to_cat.get(s, "other")
        if cat not in category_match:
            category_match[cat] = {"matched": 0, "total": 0}
        category_match[cat]["total"] += 1
        if s in matched_keys:
            category_match[cat]["matched"] += 1

    return {
        "matched":        matched,
        "missing":        missing,
        "extra":          extra,
        "jd_total":       jd_total,
        "resume_total":   len(resume_set),
        "skill_match_pct": round(skill_match_pct, 2),
        "category_match": category_match,
    }


# ── Full Pipeline Orchestration ───────────────────────────────────────────────

def analyze_match(
    resume_text: str,
    jd_text: str,
    nlp,
    st_model,
    phrase_matcher,
) -> Dict:
    """Run the full NLP matching pipeline on a resume and job description.

    Pipeline:
        1. Clean both texts
        2. Detect sections in resume
        3. Extract skills and entities from both texts
        4. Generate full-document embeddings
        5. Generate per-section embeddings for resume sections
        6. Compute overall cosine similarity score
        7. Compute skill overlap (matched / missing / extra)
        8. Return structured result dict

    Args:
        resume_text:    Raw text of the resume.
        jd_text:        Raw text of the job description.
        nlp:            Loaded spaCy Language model.
        st_model:       Loaded SentenceTransformer model.
        phrase_matcher: spaCy PhraseMatcher (built from skills taxonomy).

    Returns:
        Dict with the following keys:
            "overall_score"     → float (0–100), semantic similarity
            "skill_overlap"     → dict (matched/missing/extra + counts)
            "resume_skills"     → list[str]
            "jd_skills"         → list[str]
            "resume_entities"   → dict[label → list[str]]
            "jd_entities"       → dict[label → list[str]]
            "resume_sections"   → dict[section → text]
            "section_scores"    → dict[section → float] (per-section similarity)
            "resume_text_clean" → cleaned resume text
            "jd_text_clean"     → cleaned JD text
    """
    from src.preprocessor import clean_text, detect_sections
    from src.entity_extractor import extract_all
    from src.embedder import get_embedding, get_section_embeddings

    # 1. Clean
    resume_clean = clean_text(resume_text)
    jd_clean     = clean_text(jd_text)

    # 2. Detect sections in resume
    resume_sections = detect_sections(resume_clean)

    # 3. Extract skills + entities
    resume_extraction = extract_all(resume_clean, nlp, phrase_matcher)
    jd_extraction     = extract_all(jd_clean,     nlp, phrase_matcher)

    resume_skills   = resume_extraction["skills"]
    jd_skills       = jd_extraction["skills"]
    resume_entities = resume_extraction["entities"]
    jd_entities     = jd_extraction["entities"]

    # 4. Full document embeddings
    resume_emb = get_embedding(resume_clean, st_model)
    jd_emb     = get_embedding(jd_clean,     st_model)

    # 5. Per-section embeddings (skip "full" for section comparison)
    section_texts = {k: v for k, v in resume_sections.items() if k != "full"}
    section_embs  = get_section_embeddings(section_texts, st_model)

    # 6. Overall similarity
    overall_score = compute_similarity(resume_emb, jd_emb)

    # 7. Per-section similarity against full JD embedding
    section_scores: Dict[str, float] = {}
    for section_name, section_emb in section_embs.items():
        section_scores[section_name] = compute_similarity(section_emb, jd_emb)

    # 8. Skill overlap
    skill_overlap = compute_skill_overlap(resume_skills, jd_skills)

    logger.info(
        "Match analysis complete: overall=%.1f%%, skill_match=%.1f%%",
        overall_score,
        skill_overlap["skill_match_pct"],
    )

    return {
        "overall_score":     overall_score,
        "skill_overlap":     skill_overlap,
        "resume_skills":     resume_skills,
        "jd_skills":         jd_skills,
        "resume_entities":   resume_entities,
        "jd_entities":       jd_entities,
        "resume_sections":   resume_sections,
        "section_scores":    section_scores,
        "resume_text_clean": resume_clean,
        "jd_text_clean":     jd_clean,
    }


# ── Keyword Highlighting ──────────────────────────────────────────────────────

def highlight_text(text: str, skills: List[str], color: str = "#2dba4e") -> str:
    """Wrap matched skill terms in the text with an HTML highlight span.

    This is used to render highlighted resume text in Streamlit via
    st.markdown(..., unsafe_allow_html=True).

    The base text is HTML-escaped first so that literal ``<``, ``>``, and ``&``
    characters in source documents (PDF/DOCX/TXT) are rendered as text rather
    than interpreted as HTML.  The ``<mark>`` tags inserted by this function
    are applied *after* escaping so they are not double-escaped.

    Args:
        text:   The text to highlight (cleaned resume text).
        skills: List of skill strings to highlight.
        color:  Background highlight color (default: green).

    Returns:
        HTML string with matched terms wrapped in <mark> spans.
    """
    import re

    if not skills:
        # Still escape so the caller can always use unsafe_allow_html=True safely
        return html.escape(text)

    # Escape HTML special chars in the base text before inserting any tags
    escaped_text = html.escape(text)

    # Sort by length descending so longer matches (e.g., "machine learning")
    # are highlighted before shorter substrings (e.g., "learning")
    sorted_skills = sorted(skills, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(html.escape(s)) for s in sorted_skills) + r")\b",
        re.IGNORECASE,
    )

    def replace_match(m: re.Match) -> str:
        return (
            f'<mark style="background-color:{color};'
            f'color:#000;border-radius:3px;padding:1px 3px;">'
            f"{m.group(0)}</mark>"
        )

    return pattern.sub(replace_match, escaped_text)
