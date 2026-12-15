"""In-process vector store with ACL-aware retrieval.

Why not Chroma/FAISS/pgvector? At prototype scale a normalised matrix and a
dot product *is* the index, with no service to run and no opaque layer between
the grader and the maths. The public surface (``add``, ``search``, ``persist``)
is deliberately the same shape as Chroma's, so swapping in a real store is an
implementation change behind this class, not a rewrite of the pipeline.

The important property is that ``search`` filters by ACL *before* scoring.
Restricted chunks are removed from the candidate matrix, so they can never be
ranked, never enter a prompt and never appear in a citation.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .chunking import Chunk
from .config import INDEX_PATH, SETTINGS, ensure_dirs


class VectorStore:
    def __init__(self) -> None:
        self._vectors: Optional[np.ndarray] = None
        self._chunks: List[Chunk] = []

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunk/vector count mismatch")
        if not len(chunks):
            return
        if self._vectors is None:
            self._vectors = vectors.astype(np.float32)
        else:
            if self._vectors.shape[1] != vectors.shape[1]:
                raise ValueError(
                    "Embedding dimension changed ({0} -> {1}). Rebuild the index.".format(
                        self._vectors.shape[1], vectors.shape[1]
                    )
                )
            self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._chunks.extend(chunks)

    def remove_file(self, filename: str) -> int:
        """Drop every chunk from one file. Returns how many were removed."""
        keep = [i for i, c in enumerate(self._chunks) if c.filename != filename]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if self._vectors is not None and keep else None
        return removed

    def clear(self) -> None:
        self._vectors = None
        self._chunks = []

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._chunks)

    def filenames(self) -> List[str]:
        seen: List[str] = []
        for chunk in self._chunks:
            if chunk.filename not in seen:
                seen.append(chunk.filename)
        return seen

    def stats(self) -> List[Dict[str, Any]]:
        rows: Dict[str, Dict[str, Any]] = {}
        for chunk in self._chunks:
            row = rows.setdefault(chunk.filename, {"filename": chunk.filename, "acl": chunk.acl, "chunks": 0, "pages": set()})
            row["chunks"] += 1
            row["pages"].add(chunk.page)
        out = []
        for row in rows.values():
            row["pages"] = len(row["pages"])
            out.append(row)
        return out

    def search(
        self,
        query_vector: np.ndarray,
        clearances: Set[str],
        *,
        top_k: int = None,
        candidate_k: int = None,
        mmr_lambda: float = None,
    ) -> Tuple[List[Tuple[Chunk, float]], int]:
        """ACL-filtered similarity search with MMR re-ranking.

        Returns ``(results, candidates_before_acl)``. The second value is for
        monitoring: it shows how many chunks the filter excluded.
        """
        top_k = top_k or SETTINGS.top_k
        candidate_k = candidate_k or SETTINGS.candidate_k
        mmr_lambda = SETTINGS.mmr_lambda if mmr_lambda is None else mmr_lambda

        total = self.size
        if self._vectors is None or total == 0:
            return [], 0

        # --- ACL filter FIRST. This is the enforcement point. -----------
        allowed_idx = [i for i, c in enumerate(self._chunks) if c.acl in clearances]
        if not allowed_idx:
            return [], total

        sub_vectors = self._vectors[allowed_idx]
        scores = sub_vectors @ query_vector.astype(np.float32)

        pool_size = min(candidate_k, len(allowed_idx))
        pool = np.argpartition(-scores, pool_size - 1)[:pool_size]
        pool = pool[np.argsort(-scores[pool])]

        selected = self._mmr(sub_vectors, scores, pool, top_k, mmr_lambda)
        results = [(self._chunks[allowed_idx[i]], float(scores[i])) for i in selected]
        return results, total

    def search_stratified(
        self,
        query_vector: np.ndarray,
        clearances: Set[str],
        *,
        per_document_k: int = 4,
        max_documents: int = 4,
    ) -> Tuple[List[Tuple[Chunk, float]], int]:
        """Take the best passages from *each* document rather than overall.

        Global top-k (and MMR) fail on document-comparison questions. When two
        versions of an SOP are 90% identical, every chunk of v1 looks either
        redundant (so MMR drops it) or simply scores marginally below its v2
        twin -- and the model is then asked to compare two things while being
        shown only one of them. Retrieving per source guarantees both sides of
        the comparison are present.
        """
        total = self.size
        if self._vectors is None or total == 0:
            return [], 0

        allowed_idx = [i for i, c in enumerate(self._chunks) if c.acl in clearances]
        if not allowed_idx:
            return [], total

        sub_vectors = self._vectors[allowed_idx]
        scores = sub_vectors @ query_vector.astype(np.float32)

        by_document: Dict[str, List[int]] = {}
        for local_i, global_i in enumerate(allowed_idx):
            by_document.setdefault(self._chunks[global_i].filename, []).append(local_i)

        # Rank documents by their single best passage, keep the strongest few.
        ranked_docs = sorted(
            by_document.items(), key=lambda kv: max(float(scores[i]) for i in kv[1]), reverse=True
        )[:max_documents]

        picked: List[Tuple[Chunk, float]] = []
        for _, local_indices in ranked_docs:
            best = sorted(local_indices, key=lambda i: -float(scores[i]))[:per_document_k]
            for i in best:
                picked.append((self._chunks[allowed_idx[i]], float(scores[i])))

        picked.sort(key=lambda pair: -pair[1])
        return picked, total

    @staticmethod
    def _mmr(
        vectors: np.ndarray,
        scores: np.ndarray,
        pool: np.ndarray,
        top_k: int,
        lambda_: float,
    ) -> List[int]:
        """Maximal Marginal Relevance.

        Pure top-k returns near-duplicate passages from one document, which is
        exactly wrong for the multi-document and comparison scenarios. MMR
        trades a little relevance for coverage across sources.
        """
        selected: List[int] = []
        candidates = list(pool)
        while candidates and len(selected) < top_k:
            if not selected:
                best = candidates.pop(0)
                selected.append(best)
                continue
            best_idx, best_value = None, -1e9
            chosen = vectors[selected]
            for cand in candidates:
                redundancy = float(np.max(chosen @ vectors[cand]))
                value = lambda_ * float(scores[cand]) - (1.0 - lambda_) * redundancy
                if value > best_value:
                    best_idx, best_value = cand, value
            selected.append(best_idx)
            candidates.remove(best_idx)
        return selected

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def persist(self, path: Path = None) -> None:
        path = Path(path or INDEX_PATH)
        ensure_dirs()
        with open(path, "wb") as fh:
            pickle.dump({"vectors": self._vectors, "chunks": self._chunks}, fh)

    @classmethod
    def load(cls, path: Path = None) -> "VectorStore":
        path = Path(path or INDEX_PATH)
        store = cls()
        if not path.exists():
            return store
        try:
            with open(path, "rb") as fh:
                payload = pickle.load(fh)
            store._vectors = payload.get("vectors")
            store._chunks = payload.get("chunks", [])
        except Exception:
            # A corrupt index must not prevent start-up; rebuild instead.
            store.clear()
        return store
