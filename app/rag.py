"""Pipeline orchestration: ingest -> embed -> store -> retrieve -> generate.

This module is the only place that knows the order of operations. Each stage
behind it (parsing, chunking, embedding, storage, generation) is swappable
without touching the others, which is what the "maintainability" requirement
is really asking for.

Abstention is enforced in two independent places:

  1. a retrieval floor -- if the best chunk scores below ``min_similarity`` we
     answer "not found" without calling the LLM at all. Deterministic, free,
     and impossible for a model to talk its way past.
  2. a prompt contract -- the model must emit INSUFFICIENT_EVIDENCE when the
     context is inadequate, which catches the case where chunks are topically
     close but do not actually contain the fact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import llm as llm_module
from . import monitoring
from .auth import DEFAULT_ACL, User
from .chunking import Chunk, chunk_pages
from .config import SETTINGS
from .embeddings import BaseEmbedder, get_embedder
from .ingest import IngestError, load_document
from .vectorstore import VectorStore

NOT_FOUND_MARKER = "INSUFFICIENT_EVIDENCE"

ABSTAIN_MESSAGE = (
    "I could not find that information in the documents you have access to.\n\n"
    "I have not guessed an answer. If you believe the information exists, it may be in a "
    "document that has not been uploaded, or one your role is not cleared to read."
)


@dataclass
class IngestResult:
    filename: str
    acl: str
    pages: int
    chunks: int


@dataclass
class Answer:
    question: str
    text: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    passages: List[Dict[str, Any]] = field(default_factory=list)
    abstained: bool = False
    latency_ms: float = 0.0
    provider: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    top_score: float = 0.0
    candidates_before_acl: int = 0
    error: Optional[str] = None


class RAGPipeline:
    def __init__(self, store: VectorStore = None, embedder: BaseEmbedder = None) -> None:
        self.store = store if store is not None else VectorStore.load()
        self._embedder = embedder

    @property
    def embedder(self) -> BaseEmbedder:
        # Lazy: loading MiniLM costs a few seconds, so don't pay it at import.
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def ingest_file(self, path: Path, acl: str = DEFAULT_ACL, *, persist: bool = True) -> IngestResult:
        path = Path(path)
        try:
            pages = load_document(path)
        except IngestError as exc:
            monitoring.log_ingest(filename=path.name, acl=acl, pages=0, chunks=0, error=str(exc))
            raise

        chunks = chunk_pages(pages, filename=path.name, acl=acl)
        if not chunks:
            error = "No chunks produced from '{0}'".format(path.name)
            monitoring.log_ingest(filename=path.name, acl=acl, pages=len(pages), chunks=0, error=error)
            raise IngestError(error)

        # Re-ingesting the same filename replaces it rather than duplicating.
        self.store.remove_file(path.name)

        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.add(chunks, vectors)
        if persist:
            self.store.persist()

        monitoring.log_ingest(filename=path.name, acl=acl, pages=len(pages), chunks=len(chunks))
        return IngestResult(filename=path.name, acl=acl, pages=len(pages), chunks=len(chunks))

    def rebuild_from(self, specs: List[Dict[str, str]]) -> List[IngestResult]:
        """Clear and re-ingest a whole corpus in one pass.

        All chunks are embedded in a single call rather than file by file.
        That is required for the TF-IDF fallback -- its vector space is the
        fitted vocabulary, so embedding one file at a time would produce a
        different dimensionality per file -- and it is faster for MiniLM too.
        """
        self.store.clear()

        all_chunks: List[Chunk] = []
        results: List[IngestResult] = []
        for spec in specs:
            path = Path(spec["path"])
            acl = spec.get("acl", DEFAULT_ACL)
            try:
                pages = load_document(path)
            except IngestError as exc:
                monitoring.log_ingest(filename=path.name, acl=acl, pages=0, chunks=0, error=str(exc))
                raise
            chunks = chunk_pages(pages, filename=path.name, acl=acl)
            all_chunks.extend(chunks)
            results.append(IngestResult(path.name, acl, len(pages), len(chunks)))
            monitoring.log_ingest(filename=path.name, acl=acl, pages=len(pages), chunks=len(chunks))

        if all_chunks:
            vectors = self.embedder.embed_documents([c.text for c in all_chunks])
            self.store.add(all_chunks, vectors)
        self.store.persist()
        return results

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    @staticmethod
    def _search_query(question: str, history: List[Dict[str, str]] = None) -> str:
        """Resolve short follow-ups against the previous question.

        "What about part-timers?" embeds poorly on its own. Prepending the last
        user turn recovers the topic. This is a cheap stand-in for a proper
        LLM query-rewrite step; the limitation is documented in the README.
        """
        if not history:
            return question
        looks_like_followup = len(question) < 80 or re.search(
            r"\b(it|that|they|those|this|them|he|she|also|what about|and)\b", question, re.IGNORECASE
        )
        if not looks_like_followup:
            return question
        previous = [t["content"] for t in history if t.get("role") == "user"]
        if not previous:
            return question
        return "{0}\n{1}".format(previous[-1], question)

    _COMPARISON_RE = re.compile(
        r"\b(compare|comparison|differ|difference|differences|changed?|changes|"
        r"version\s*\d|v\d\b|between .+ and |versus|vs\.?)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_comparison(cls, question: str) -> bool:
        """Route comparison questions to stratified (per-document) retrieval."""
        return bool(cls._COMPARISON_RE.search(question or ""))

    def answer(self, question: str, user: User, history: List[Dict[str, str]] = None) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(question="", text="Please enter a question.", abstained=True)

        with monitoring.Timer() as timer:
            result = self._answer_inner(question, user, history)
        result.latency_ms = timer.ms

        monitoring.log_query(
            user=user.username,
            role=user.role,
            question=question,
            latency_ms=result.latency_ms,
            retrieved=len(result.passages),
            candidates_before_acl=result.candidates_before_acl,
            top_score=result.top_score,
            abstained=result.abstained,
            llm_provider=result.provider,
            usage=result.usage,
            error=result.error,
        )
        return result

    def _answer_inner(self, question: str, user: User, history: List[Dict[str, str]] = None) -> Answer:
        if self.store.size == 0:
            return Answer(
                question=question,
                text="No documents have been indexed yet. Upload a document to get started.",
                abstained=True,
            )

        try:
            query_vector = self.embedder.embed_query(self._search_query(question, history))
        except Exception as exc:
            monitoring.log_error(where="embed_query", message=str(exc))
            return Answer(
                question=question,
                text="The retrieval service is unavailable. Please try again.",
                abstained=True,
                error=str(exc),
            )

        if self._is_comparison(question):
            hits, total_candidates = self.store.search_stratified(query_vector, user.clearances)
        else:
            hits, total_candidates = self.store.search(query_vector, user.clearances)
        top_score = hits[0][1] if hits else 0.0

        # --- Abstention gate 1: nothing cleared, or nothing close enough ---
        if not hits or top_score < SETTINGS.min_similarity:
            return Answer(
                question=question,
                text=ABSTAIN_MESSAGE,
                abstained=True,
                top_score=top_score,
                candidates_before_acl=total_candidates,
                provider="abstained-pre-llm",
            )

        passages = [
            {
                "text": chunk.text,
                "citation": chunk.citation,
                "filename": chunk.filename,
                "page": chunk.page,
                "section": chunk.section,
                "score": round(score, 4),
            }
            for chunk, score in hits
        ]

        response = llm_module.generate(question, passages, history)

        # --- Abstention gate 2: the model says the context is inadequate ---
        abstained = response.text.strip().upper().startswith(NOT_FOUND_MARKER)
        text = response.text
        if abstained:
            remainder = response.text.strip()[len(NOT_FOUND_MARKER) :].strip(" :.\n")
            text = ABSTAIN_MESSAGE + (("\n\nModel note: " + remainder) if remainder else "")
        elif NOT_FOUND_MARKER in text.upper():
            # Partial abstention: the model answered part of the question and
            # flagged the rest. Keep the answer, but render the raw marker as
            # something a non-technical employee can read.
            text = re.sub(
                NOT_FOUND_MARKER + r"\s*:?\s*",
                "**Not covered by the retrieved documents:** ",
                text,
                flags=re.IGNORECASE,
            )

        return Answer(
            question=question,
            text=text,
            citations=self._used_citations(text, passages) if not abstained else [],
            passages=passages,
            abstained=abstained,
            provider=response.provider,
            usage=response.usage,
            top_score=top_score,
            candidates_before_acl=total_candidates,
            error=response.error,
        )

    @staticmethod
    def _used_citations(answer_text: str, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Map inline [n] markers back to sources, preserving first-use order."""
        used: List[Dict[str, Any]] = []
        seen = set()
        for match in re.finditer(r"\[(\d{1,2})\]", answer_text):
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(passages) and idx not in seen:
                seen.add(idx)
                entry = dict(passages[idx])
                entry["marker"] = "[{0}]".format(idx + 1)
                used.append(entry)
        # If the model cited nothing, show what it was given: traceability
        # must not depend on the model following instructions.
        return used or [dict(p, marker="[{0}]".format(i + 1)) for i, p in enumerate(passages)]
