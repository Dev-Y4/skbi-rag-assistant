"""LLM client.

Google Gemini over plain HTTPS -- no SDK, so there is no dependency to pin and
nothing to break on Python 3.9. The key is read from the environment only.

If no key is configured the client degrades to an *extractive* answer built
from the retrieved passages. That keeps every other part of the system
demonstrable (retrieval, citations, ACL, abstention) on a machine with no
credentials, and it is honest about what it is: the UI labels it clearly.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import SETTINGS

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. You answer strictly from the \
numbered CONTEXT passages supplied with each question.

Rules, in order of priority:
1. Use ONLY the CONTEXT. Never use outside knowledge, never guess, never fill gaps.
2. If the CONTEXT does not contain enough information to answer, reply with exactly:
   INSUFFICIENT_EVIDENCE
   followed by one sentence naming what is missing. Do not speculate.
3. Cite every factual claim inline with the passage number in square brackets, e.g. [2].
   A sentence with a fact and no citation is a mistake.
4. When passages from different documents cover the same topic, consolidate them and
   cite each source.
5. When asked to compare documents, use a clear structure (a short table or labelled
   bullets) and state explicitly anything you cannot determine from the CONTEXT.
6. Be concise and factual. Do not add caveats about being an AI."""


class LLMError(Exception):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    usage: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


def build_prompt(question: str, passages: List[Dict[str, Any]], history: List[Dict[str, str]] = None) -> str:
    """Assemble the user turn: history, context block, then the question."""
    parts: List[str] = []

    if history:
        # Only the last few turns; enough to resolve "it"/"that policy" without
        # letting an old topic dominate retrieval or generation.
        lines = []
        for turn in history[-4:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            lines.append("{0}: {1}".format(role, turn.get("content", "").strip()))
        parts.append("CONVERSATION SO FAR:\n" + "\n".join(lines))

    context_lines = []
    for i, passage in enumerate(passages, start=1):
        context_lines.append(
            "[{0}] (source: {1})\n{2}".format(i, passage["citation"], passage["text"].strip())
        )
    parts.append("CONTEXT:\n" + ("\n\n".join(context_lines) if context_lines else "(no passages retrieved)"))
    parts.append("QUESTION: {0}".format(question.strip()))
    return "\n\n".join(parts)


def _extractive_answer(question: str, passages: List[Dict[str, Any]]) -> str:
    """Deterministic no-LLM fallback: quote the top passages with citations."""
    if not passages:
        return "INSUFFICIENT_EVIDENCE\nNo passages in the indexed documents matched this question."
    lines = [
        "_No LLM configured - showing the most relevant retrieved passages verbatim "
        "(extractive mode)._",
        "",
    ]
    for i, passage in enumerate(passages[:3], start=1):
        snippet = " ".join(passage["text"].split())
        if len(snippet) > 600:
            snippet = snippet[:600].rsplit(" ", 1)[0] + "..."
        lines.append("{0}. {1} [{2}]".format(i, snippet, i))
        lines.append("")
    return "\n".join(lines).strip()


def generate(
    question: str,
    passages: List[Dict[str, Any]],
    history: List[Dict[str, str]] = None,
    *,
    timeout: int = None,
) -> LLMResponse:
    """Generate a grounded answer. Never raises -- failures become responses."""
    prompt = build_prompt(question, passages, history)

    if not SETTINGS.has_llm:
        return LLMResponse(text=_extractive_answer(question, passages), provider="extractive-fallback")

    body = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,          # near-deterministic: this is retrieval, not prose
                "maxOutputTokens": SETTINGS.max_output_tokens,
                # Grounded extraction from supplied passages does not need a
                # reasoning budget, and disabling it roughly halves latency.
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
    ).encode("utf-8")

    url = GEMINI_URL.format(model=SETTINGS.llm_model, key=SETTINGS.google_api_key)
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(request, timeout=timeout or SETTINGS.llm_timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        return LLMResponse(
            text=_extractive_answer(question, passages),
            provider="extractive-fallback",
            error="LLM HTTP {0}: {1}".format(exc.code, detail),
        )
    except Exception as exc:
        return LLMResponse(
            text=_extractive_answer(question, passages),
            provider="extractive-fallback",
            error="LLM unavailable: {0}".format(exc),
        )

    try:
        candidate = payload["candidates"][0]
        text = "".join(part.get("text", "") for part in candidate["content"]["parts"]).strip()
    except (KeyError, IndexError):
        blocked = payload.get("promptFeedback", {}).get("blockReason")
        return LLMResponse(
            text=_extractive_answer(question, passages),
            provider="extractive-fallback",
            error="Empty LLM response{0}".format(" (blocked: {0})".format(blocked) if blocked else ""),
        )

    usage_raw = payload.get("usageMetadata", {})
    usage = {
        "prompt_tokens": usage_raw.get("promptTokenCount"),
        "completion_tokens": usage_raw.get("candidatesTokenCount"),
        "total_tokens": usage_raw.get("totalTokenCount"),
    }
    return LLMResponse(text=text, provider=SETTINGS.llm_model, usage=usage)
