"""
src/embedder.py
---------------
Sentence embedding generation using sentence-transformers.

Model: all-MiniLM-L6-v2 — fast, lightweight (80MB), strong semantic similarity
performance. Generates 384-dimensional embeddings.

The model is loaded once at module import time and cached. In a Streamlit app,
wrap the load_model() call with @st.cache_resource to persist across reruns.

Public API:
    load_model(model_name)             → SentenceTransformer
    get_embedding(text, model)         → np.ndarray (shape: [384])
    get_embeddings(texts, model)       → np.ndarray (shape: [N, 384])
    get_section_embeddings(sections, model) → dict[str, np.ndarray]
"""

import logging
from typing import Dict, List, Union

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "all-MiniLM-L6-v2"


# ── Model Loading ─────────────────────────────────────────────────────────────

def load_model(model_name: str = _DEFAULT_MODEL):
    """Load a sentence-transformers model.

    The model is downloaded on first call and cached locally by the
    sentence-transformers library (~80MB for all-MiniLM-L6-v2).

    Args:
        model_name: HuggingFace model name or local path.
                    Defaults to 'all-MiniLM-L6-v2'.

    Returns:
        A SentenceTransformer model instance.
    """
    from sentence_transformers import SentenceTransformer

    logger.info("Loading sentence-transformer model: %s", model_name)
    model = SentenceTransformer(model_name)
    logger.info("Model loaded.")
    return model


# ── Embedding Generation ──────────────────────────────────────────────────────

def get_embedding(text: str, model) -> np.ndarray:
    """Generate a single embedding vector for a text string.

    Args:
        text:  Input text (resume, JD, or section).
        model: Loaded SentenceTransformer model.

    Returns:
        1-D numpy array of shape [embedding_dim].
    """
    if not text or not text.strip():
        raise ValueError("Cannot generate embedding for empty text.")

    embedding = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return embedding


def get_embeddings(texts: List[str], model) -> np.ndarray:
    """Generate embeddings for a list of texts in a single batch call.

    Args:
        texts: List of text strings.
        model: Loaded SentenceTransformer model.

    Returns:
        2-D numpy array of shape [len(texts), embedding_dim].
    """
    if not texts:
        raise ValueError("texts list is empty.")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return embeddings


def get_section_embeddings(
    sections: Dict[str, str],
    model,
    skip_keys: List[str] = None,
) -> Dict[str, np.ndarray]:
    """Generate embeddings for each section in a sections dict.

    Args:
        sections:  Dict mapping section name → section text
                   (as returned by preprocessor.detect_sections).
        model:     Loaded SentenceTransformer model.
        skip_keys: Section keys to skip (default: ["full"]).

    Returns:
        Dict mapping section name → embedding array.
        Only includes sections with non-empty text.
    """
    if skip_keys is None:
        skip_keys = []  # include "full" unless explicitly skipped

    result: Dict[str, np.ndarray] = {}
    keys = [k for k, v in sections.items() if k not in skip_keys and v.strip()]
    texts = [sections[k] for k in keys]

    if not texts:
        return result

    embs = get_embeddings(texts, model)
    for key, emb in zip(keys, embs):
        result[key] = emb

    return result
