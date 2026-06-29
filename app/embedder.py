"""Embedder: computes semantic similarity between resumes and job descriptions using FAISS + sentence-transformers."""

import logging
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_MODEL: Optional[SentenceTransformer] = None
MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Raised when embedding or similarity computation fails."""
    pass


def _get_model() -> SentenceTransformer:
    """Lazily load and cache the sentence-transformer model."""
    global _MODEL
    if _MODEL is None:
        logger.info(f"Loading sentence-transformer model: {MODEL_NAME}")
        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array of vectors for cosine similarity via inner product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return vectors / norms


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode a list of texts into L2-normalized float32 embedding vectors."""
    if not texts:
        raise EmbeddingError("Cannot embed an empty list of texts.")
    try:
        model = _get_model()
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype(np.float32)
        return _normalize(embeddings)
    except Exception as e:
        raise EmbeddingError(f"Embedding failed: {e}") from e


def compute_similarity(resume_text: str, job_description: str) -> float:
    """Compute cosine similarity (0.0–100.0) between a single resume and a job description."""
    try:
        embeddings = embed_texts([resume_text, job_description])
        resume_vec = embeddings[0:1]  # shape (1, dim)
        jd_vec = embeddings[1:2]      # shape (1, dim)

        dim = resume_vec.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(jd_vec)

        distances, _ = index.search(resume_vec, 1)
        # Cosine similarity is in [-1, 1]; scale to [0, 100]
        raw_score = float(distances[0][0])
        score = max(0.0, min(100.0, (raw_score + 1.0) / 2.0 * 100.0))
        return round(score, 2)
    except EmbeddingError:
        raise
    except Exception as e:
        raise EmbeddingError(f"Similarity computation failed: {e}") from e


def batch_similarity(
    resume_texts: list[str],
    job_description: str,
) -> list[dict]:
    """Compute similarity scores for multiple resumes against one job description; returns list of {index, score}."""
    if not resume_texts:
        raise EmbeddingError("No resume texts provided for batch processing.")
    try:
        all_texts = resume_texts + [job_description]
        all_embeddings = embed_texts(all_texts)

        resume_embeddings = all_embeddings[:-1]   # shape (N, dim)
        jd_embedding = all_embeddings[-1:]        # shape (1, dim)

        dim = resume_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(jd_embedding)

        distances, _ = index.search(resume_embeddings, 1)

        results = []
        for i, dist in enumerate(distances):
            raw_score = float(dist[0])
            score = max(0.0, min(100.0, (raw_score + 1.0) / 2.0 * 100.0))
            results.append({"index": i, "similarity_score": round(score, 2)})

        return results
    except EmbeddingError:
        raise
    except Exception as e:
        raise EmbeddingError(f"Batch similarity computation failed: {e}") from e
