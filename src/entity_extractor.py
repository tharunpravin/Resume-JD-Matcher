"""
src/entity_extractor.py
-----------------------
Skill and named-entity extraction using spaCy PhraseMatcher + NER.

Two extraction strategies work in tandem:
    1. PhraseMatcher → exact / case-insensitive skill term matching against the
       curated skills taxonomy (data/skills_taxonomy.json).
    2. spaCy NER     → extracts ORG, DATE, GPE, PERSON, PRODUCT entities for
       richer resume/JD intelligence (e.g., companies, locations, dates).

Public API:
    load_skills_taxonomy(path)         → list[str]
    build_phrase_matcher(nlp, skills)  → spacy.matcher.PhraseMatcher
    extract_skills(text, nlp, matcher) → list[str]
    extract_entities(text, nlp)        → dict[str, list[str]]
    extract_all(text, nlp, matcher)    → dict
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Default path relative to this file's parent/parent (project root)
_DEFAULT_TAXONOMY_PATH = Path(__file__).parent.parent / "data" / "skills_taxonomy.json"


# ── Taxonomy Loading ──────────────────────────────────────────────────────────

def load_skills_taxonomy(path: Optional[Path] = None) -> List[str]:
    """Load the skills taxonomy from a JSON file.

    The JSON file should be either:
        - A flat list of skill strings: ["Python", "Docker", ...]
        - A dict mapping category → list:  {"programming": ["Python", ...], ...}

    Args:
        path: Path to the JSON file. Defaults to data/skills_taxonomy.json.

    Returns:
        Flat list of skill term strings.

    Raises:
        FileNotFoundError: If the taxonomy file doesn't exist.
    """
    if path is None:
        path = _DEFAULT_TAXONOMY_PATH

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Skills taxonomy not found at {path}. "
            "Ensure data/skills_taxonomy.json exists."
        )

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        skills = raw
    elif isinstance(raw, dict):
        # Flatten nested dict: {category: [skill, ...], ...}
        skills = []
        for value in raw.values():
            if isinstance(value, list):
                skills.extend(value)
            elif isinstance(value, str):
                skills.append(value)
    else:
        raise ValueError("skills_taxonomy.json must be a list or a dict of lists.")

    # Deduplicate while preserving order
    seen = set()
    unique_skills = []
    for s in skills:
        key = s.lower().strip()
        if key not in seen:
            seen.add(key)
            unique_skills.append(s.strip())

    logger.info("Loaded %d unique skills from taxonomy.", len(unique_skills))
    return unique_skills

def get_skill_categories(path: Optional[Path] = None) -> Dict[str, str]:
    """Return a mapping of skill (lowercase) -> category name."""
    if path is None:
        path = _DEFAULT_TAXONOMY_PATH
    path = Path(path)
    if not path.exists():
        return {}
    
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
        
    if not isinstance(raw, dict):
        return {}
        
    skill_to_cat = {}
    for cat, skills in raw.items():
        for s in skills:
            skill_to_cat[s.lower().strip()] = cat
    return skill_to_cat


# ── PhraseMatcher Builder ─────────────────────────────────────────────────────

def build_phrase_matcher(nlp, skills: List[str]):
    """Build a spaCy PhraseMatcher from the skill list.

    Uses LOWER attribute for case-insensitive matching.

    Args:
        nlp:    Loaded spaCy Language model.
        skills: List of skill term strings from the taxonomy.

    Returns:
        A configured spacy.matcher.PhraseMatcher instance.
    """
    from spacy.matcher import PhraseMatcher

    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    # Batch-create Doc patterns using nlp.pipe for efficiency
    patterns = list(nlp.pipe(skills))
    matcher.add("SKILL", patterns)
    logger.info("PhraseMatcher built with %d patterns.", len(patterns))
    return matcher


# ── Skill Extraction ──────────────────────────────────────────────────────────

def extract_skills(text: str, nlp, matcher) -> List[str]:
    """Extract skill terms from text using the PhraseMatcher.

    Args:
        text:    Input text (resume or JD).
        nlp:     Loaded spaCy Language model.
        matcher: PhraseMatcher built with build_phrase_matcher().

    Returns:
        Deduplicated list of matched skill term strings (original casing from
        the taxonomy, not from the input text).
    """
    doc = nlp(text[:500_000])  # Guard against very long texts
    matches = matcher(doc)

    found: Dict[str, str] = {}  # lowercased → original casing
    for match_id, start, end in matches:
        span_text = doc[start:end].text
        key = span_text.lower()
        if key not in found:
            found[key] = span_text

    return list(found.values())


# ── NER Entity Extraction ─────────────────────────────────────────────────────

_ENTITY_LABELS = {"ORG", "DATE", "GPE", "PERSON", "PRODUCT", "NORP", "FAC", "LOC"}


def extract_entities(text: str, nlp) -> Dict[str, List[str]]:
    """Extract named entities from text using spaCy NER.

    Args:
        text: Input text.
        nlp:  Loaded spaCy Language model (must have an NER component).

    Returns:
        Dict mapping entity label → deduplicated list of entity strings.
        Example: {"ORG": ["Google", "MIT"], "GPE": ["San Francisco"], ...}
    """
    doc = nlp(text[:500_000])
    entities: Dict[str, List[str]] = {}

    for ent in doc.ents:
        if ent.label_ in _ENTITY_LABELS:
            label = ent.label_
            if label not in entities:
                entities[label] = []
            val = ent.text.strip()
            # Deduplicate case-insensitively
            existing_lower = {e.lower() for e in entities[label]}
            if val.lower() not in existing_lower:
                entities[label].append(val)

    return entities


# ── Combined Extraction ───────────────────────────────────────────────────────

def extract_all(text: str, nlp, matcher) -> Dict:
    """Run both skill extraction and NER on the given text.

    Args:
        text:    Input text.
        nlp:     Loaded spaCy Language model.
        matcher: PhraseMatcher built with build_phrase_matcher().

    Returns:
        Dict with keys:
            "skills"   → list[str] of matched skill terms
            "entities" → dict[str, list[str]] of NER results
    """
    skills = extract_skills(text, nlp, matcher)
    entities = extract_entities(text, nlp)
    return {"skills": skills, "entities": entities}
