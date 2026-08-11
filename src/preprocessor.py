"""
src/preprocessor.py
-------------------
Text cleaning, normalization, and segmentation utilities.

Pipeline:
    1. clean_text()     → strip noise, normalize whitespace
    2. segment_text()   → spaCy sentence/paragraph segmentation
    3. detect_sections()→ heuristic section parser (Experience, Skills, Education…)
"""

import re
from typing import Dict, List, Optional

# ── Text Cleaning ─────────────────────────────────────────────────────────────

# Patterns for common resume/JD noise
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTILINE_RE  = re.compile(r"\n{3,}")
_PAGE_BREAK_RE = re.compile(r"\x0c")                          # form-feed char
_URL_RE        = re.compile(r"https?://\S+|www\.\S+")         # remove URLs
_EMAIL_RE      = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")       # keep emails for now
_PHONE_RE      = re.compile(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")


def clean_text(text: str, remove_urls: bool = True) -> str:
    """Clean raw extracted text for NLP processing.

    Steps:
        - Remove page-break characters
        - Optionally strip URLs
        - Normalize horizontal whitespace (collapse spaces/tabs)
        - Collapse excessive blank lines (3+ → 2)
        - Strip leading/trailing whitespace

    Args:
        text:        Raw text string.
        remove_urls: Whether to strip http/www URLs (default True).

    Returns:
        Cleaned text string.
    """
    text = _PAGE_BREAK_RE.sub("\n", text)

    if remove_urls:
        text = _URL_RE.sub("", text)

    # Collapse horizontal whitespace (but preserve newlines)
    lines = text.split("\n")
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in lines]
    text = "\n".join(lines)

    # Collapse 3+ blank lines → 2
    text = _MULTILINE_RE.sub("\n\n", text)

    return text.strip()


# ── Section Detection ─────────────────────────────────────────────────────────

# Common section headings in resumes and job descriptions
_SECTION_PATTERNS: Dict[str, List[str]] = {
    "summary":    ["summary", "profile", "objective", "about me", "overview"],
    "experience": ["experience", "work experience", "employment", "work history",
                   "professional experience", "career history"],
    "education":  ["education", "academic background", "qualifications",
                   "degrees", "academic history"],
    "skills":     ["skills", "technical skills", "core competencies",
                   "competencies", "technologies", "tools", "expertise",
                   "key skills", "proficiencies"],
    "projects":   ["projects", "personal projects", "key projects",
                   "portfolio", "notable projects"],
    "certifications": ["certifications", "certificates", "licenses",
                       "accreditations", "credentials"],
    "publications": ["publications", "papers", "research", "articles"],
    "awards":     ["awards", "honors", "achievements", "accomplishments"],
    "languages":  ["languages", "language skills"],
    "interests":  ["interests", "hobbies", "activities"],
    "requirements": ["requirements", "qualifications", "what we're looking for",
                     "what you'll bring", "minimum qualifications",
                     "preferred qualifications", "responsibilities",
                     "what you'll do", "job duties"],
}

def _build_section_re() -> re.Pattern:
    """Build a compiled regex that matches section header lines."""
    all_keywords = []
    for terms in _SECTION_PATTERNS.values():
        for term in terms:
            all_keywords.append(re.escape(term))
    pattern = r"^(?:" + "|".join(all_keywords) + r")\s*:?\s*$"
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


_SECTION_HEADER_RE = _build_section_re()


def detect_sections(text: str) -> Dict[str, str]:
    """Heuristically split text into named sections.

    Uses a line-by-line approach: if a line matches a known section heading,
    subsequent lines belong to that section until the next heading.

    Args:
        text: Cleaned resume or JD text.

    Returns:
        Dict mapping canonical section name → section text.
        Always includes a "full" key with the entire text.
        Unrecognized content goes into "other".
    """
    sections: Dict[str, List[str]] = {"other": []}
    current_section = "other"

    for line in text.split("\n"):
        stripped = line.strip()
        # Check if this line is a section header
        matched_section: Optional[str] = None
        for canonical, terms in _SECTION_PATTERNS.items():
            for term in terms:
                if re.match(rf"^{re.escape(term)}\s*:?\s*$", stripped, re.IGNORECASE):
                    matched_section = canonical
                    break
            if matched_section:
                break

        if matched_section:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(line)

    # Join lists to strings and strip empty sections
    result: Dict[str, str] = {}
    for key, lines in sections.items():
        content = "\n".join(lines).strip()
        if content:
            result[key] = content

    result["full"] = text
    return result


# ── Sentence Segmentation ─────────────────────────────────────────────────────

def segment_text(text: str, nlp) -> List[str]:
    """Segment text into sentences using spaCy.

    Args:
        text: Cleaned text to segment.
        nlp:  A loaded spaCy Language model.

    Returns:
        List of sentence strings.
    """
    # spaCy has a 1M character default limit; handle long docs gracefully
    max_length = 500_000
    if len(text) > max_length:
        text = text[:max_length]

    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
