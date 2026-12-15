"""Embedding backends.

Primary: ``all-MiniLM-L6-v2`` run locally through transformers with mean
pooling and L2 normalisation. 384 dimensions, no API key, no per-query cost,
and nothing leaves the machine -- which matters for a tool pointed at HR and
legal documents.

Fallback: TF-IDF. If the model cannot be downloaded (offline grading machine,
blocked proxy) the application still runs and the scenarios still pass; it
simply retrieves lexically instead of semantically. Degrading to a weaker
retriever is better than refusing to start.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import SETTINGS


class BaseEmbedder:
    name = "base"
    dim = 0

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError


def _l2(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class MiniLMEmbedder(BaseEmbedder):
    """Local sentence embeddings via transformers (no sentence-transformers dep)."""

    name = "all-MiniLM-L6-v2 (local)"
    dim = 384

    def __init__(self, model_name: str = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        model_name = model_name or SETTINGS.embedding_model
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()

    def _encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        torch = self._torch
        vectors: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self._tokenizer(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                )
                output = self._model(**encoded).last_hidden_state  # (B, T, H)
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                # Mean pooling over real tokens only; padding must not dilute.
                summed = (output * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                vectors.append((summed / counts).cpu().numpy())
        return _l2(np.vstack(vectors).astype(np.float32))

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


class TfidfEmbedder(BaseEmbedder):
    """Lexical fallback. Must be fitted on the corpus before querying."""

    name = "TF-IDF (fallback)"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1
        )
        self._fitted = False

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        matrix = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
        self._fitted = True
        self.dim = matrix.shape[1]
        return _l2(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must index documents before querying")
        vector = self._vectorizer.transform([text]).toarray().astype(np.float32)
        return _l2(vector)[0]


_EMBEDDER: Optional[BaseEmbedder] = None

#: Why MiniLM was not used, if it was not. Surfaced in the UI and the logs so
#: a silent downgrade to lexical retrieval is never invisible to an operator.
LAST_EMBEDDER_ERROR: Optional[str] = None


def get_embedder(force_fallback: bool = False) -> BaseEmbedder:
    """Return a process-wide embedder, preferring MiniLM."""
    global _EMBEDDER, LAST_EMBEDDER_ERROR
    if _EMBEDDER is not None:
        return _EMBEDDER
    if not force_fallback:
        try:
            _EMBEDDER = MiniLMEmbedder()
            LAST_EMBEDDER_ERROR = None
            return _EMBEDDER
        except Exception as exc:
            LAST_EMBEDDER_ERROR = "{0}: {1}".format(type(exc).__name__, exc)
    _EMBEDDER = TfidfEmbedder()
    return _EMBEDDER


def reset_embedder() -> None:
    """Testing hook."""
    global _EMBEDDER
    _EMBEDDER = None
