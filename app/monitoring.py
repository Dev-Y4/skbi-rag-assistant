"""Lightweight observability: structured JSONL events.

Deliberately dependency-free. Every query, error and feedback vote lands in
one append-only file that can be tailed, grepped or loaded into pandas. In a
real deployment this would be the same schema emitted to OpenTelemetry.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import LOG_PATH, ensure_dirs

_LOCK = threading.Lock()


def _write(event: Dict[str, Any]) -> None:
    ensure_dirs()
    event["ts"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(event, ensure_ascii=False)
    with _LOCK:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class Timer:
    """Context manager measuring wall-clock milliseconds."""

    def __init__(self) -> None:
        self.ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.ms = round((time.perf_counter() - self._start) * 1000, 1)


def log_query(
    *,
    user: str,
    role: str,
    question: str,
    latency_ms: float,
    retrieved: int,
    candidates_before_acl: int,
    top_score: float,
    abstained: bool,
    llm_provider: str,
    usage: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    _write(
        {
            "event": "query",
            "user": user,
            "role": role,
            "question": question,
            "latency_ms": latency_ms,
            "chunks_retrieved": retrieved,
            "candidates_before_acl": candidates_before_acl,
            "top_score": round(float(top_score), 4),
            "abstained": abstained,
            "llm_provider": llm_provider,
            "usage": usage or {},
            "error": error,
        }
    )


def log_ingest(*, filename: str, acl: str, pages: int, chunks: int, error: Optional[str] = None) -> None:
    _write(
        {
            "event": "ingest",
            "filename": filename,
            "acl": acl,
            "pages": pages,
            "chunks": chunks,
            "error": error,
        }
    )


def log_feedback(*, user: str, question: str, helpful: bool, note: str = "") -> None:
    _write({"event": "feedback", "user": user, "question": question, "helpful": helpful, "note": note})


def log_error(*, where: str, message: str) -> None:
    _write({"event": "error", "where": where, "message": message})


def read_events(limit: int = 200) -> List[Dict[str, Any]]:
    """Most recent events, newest last. Returns [] if nothing logged yet."""
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, "r", encoding="utf-8") as fh:
        lines = fh.readlines()[-limit:]
    out: List[Dict[str, Any]] = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
