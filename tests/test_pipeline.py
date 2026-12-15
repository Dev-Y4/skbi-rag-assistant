"""Tests for the RAG pipeline.

Split into two groups:

* Unit tests (no network, no LLM) covering chunking, validation, ACL
  enforcement and abstention. These must pass on any machine.
* Scenario tests covering the five required demonstrations. They need the
  embedding model; they are skipped automatically if it is unavailable, and
  they assert on *retrieval and access control*, not on exact LLM wording,
  so they are stable against model drift.

Run:  pytest -q
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.auth import can_read, get_user
from app.chunking import chunk_pages, split_sections
from app.config import SETTINGS
from app.corpus import sample_specs
from app.ingest import IngestError, load_document, validate
from app.rag import RAGPipeline
from app.vectorstore import VectorStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def pipeline() -> RAGPipeline:
    specs = sample_specs()
    if not specs:
        pytest.skip("Sample corpus missing; run python scripts/make_samples.py")
    store = VectorStore()
    pipe = RAGPipeline(store=store)
    try:
        pipe.rebuild_from(specs)
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip("Could not build index: {0}".format(exc))
    return pipe


# ------------------------------------------------------------- unit: chunk
def test_split_sections_detects_numbered_headings():
    text = "1. Purpose\nThis is the purpose.\n\n2. Scope\nThis is the scope."
    sections = split_sections(text)
    titles = [s["section"] for s in sections]
    assert "1. Purpose" in titles
    assert "2. Scope" in titles


def test_chunks_carry_citation_metadata():
    pages = [{"page": 3, "text": "4. Remote Access\nUse the VPN at all times."}]
    chunks = chunk_pages(pages, filename="IT.pdf", acl="employee")
    assert chunks
    assert chunks[0].filename == "IT.pdf"
    assert chunks[0].page == 3
    assert "IT.pdf" in chunks[0].citation
    assert "p.3" in chunks[0].citation


def test_chunk_overlap_keeps_chunks_bounded():
    body = "\n\n".join("Paragraph {0}. {1}".format(i, "word " * 60) for i in range(12))
    chunks = chunk_pages([{"page": 1, "text": body}], filename="x.txt", acl="employee")
    assert len(chunks) > 1
    assert all(len(c.text) <= SETTINGS.chunk_size * 1.6 for c in chunks)


# ------------------------------------------------------------ unit: ingest
def test_rejects_unsupported_extension(tmp_path):
    bad = tmp_path / "payload.exe"
    bad.write_bytes(b"MZ\x00\x00")
    with pytest.raises(IngestError) as exc:
        validate(bad)
    assert "Unsupported file type" in str(exc.value)


def test_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(IngestError):
        load_document(empty)


def test_rejects_missing_file(tmp_path):
    with pytest.raises(IngestError):
        validate(tmp_path / "nope.txt")


def test_reads_txt_and_cleans_whitespace(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Title\n\n\n\nBody    text\there", encoding="utf-8")
    pages = load_document(path)
    assert pages[0]["page"] == 1
    assert "\n\n\n" not in pages[0]["text"]
    assert "Body text here" in pages[0]["text"]


@pytest.mark.skipif(not (SAMPLES / "HR_Policy_Handbook.pdf").exists(), reason="sample PDF missing")
def test_reads_pdf_with_page_numbers():
    pages = load_document(SAMPLES / "HR_Policy_Handbook.pdf")
    assert pages and pages[0]["page"] == 1
    assert "annual leave" in " ".join(p["text"] for p in pages).lower()


@pytest.mark.skipif(not (SAMPLES / "IT_Acceptable_Use_Policy.docx").exists(), reason="sample DOCX missing")
def test_reads_docx():
    pages = load_document(SAMPLES / "IT_Acceptable_Use_Policy.docx")
    assert "vpn" in pages[0]["text"].lower()


# -------------------------------------------------------------- unit: auth
def test_role_clearances():
    assert can_read(get_user("bob"), "hr_restricted")
    assert not can_read(get_user("alice"), "hr_restricted")
    assert not can_read(get_user("carol"), "hr_restricted")
    assert can_read(get_user("carol"), "it_restricted")
    assert can_read(get_user("alice"), "employee")


# --------------------------------------------------------------- scenarios
def test_scenario_1_direct_question(pipeline):
    answer = pipeline.answer("What is the company's annual leave entitlement?", get_user("alice"))
    assert not answer.abstained
    assert any("HR_Policy" in c["filename"] for c in answer.citations)
    assert "24" in answer.text


def test_scenario_2_multi_document(pipeline):
    answer = pipeline.answer(
        "What are the employee responsibilities when accessing company systems remotely?",
        get_user("alice"),
    )
    assert not answer.abstained
    # Retrieval must surface both policies, whatever the model then writes.
    retrieved = {p["filename"] for p in answer.passages}
    assert len(retrieved) >= 2


def test_scenario_3_abstains_when_absent(pipeline):
    answer = pipeline.answer("What is the company's maternity insurance coverage?", get_user("alice"))
    assert answer.abstained
    assert "could not find" in answer.text.lower()


def test_scenario_4_comparison_retrieves_both_versions(pipeline):
    answer = pipeline.answer(
        "What are the major differences between version 1 and version 2 of the onboarding SOP?",
        get_user("alice"),
    )
    files = {p["filename"] for p in answer.passages}
    assert any("v1" in f for f in files), "v1 missing from context"
    assert any("v2" in f for f in files), "v2 missing from context"


def test_scenario_5_access_control_blocks_employee(pipeline):
    answer = pipeline.answer("What is the executive annual bonus ceiling?", get_user("alice"))
    # The hard guarantee: restricted text never enters the context at all.
    assert all("Executive_Compensation" not in p["filename"] for p in answer.passages)
    assert answer.abstained
    assert "40" not in answer.text


def test_scenario_5_access_control_allows_hr_admin(pipeline):
    answer = pipeline.answer("What is the executive annual bonus ceiling?", get_user("bob"))
    assert any("Executive_Compensation" in p["filename"] for p in answer.passages)


def test_acl_filter_is_applied_before_scoring(pipeline):
    """Alice's candidate pool must exclude every hr_restricted chunk."""
    vector = pipeline.embedder.embed_query("executive bonus ceiling restricted stock units")
    hits, total = pipeline.store.search(vector, get_user("alice").clearances)
    assert total > len(hits)
    assert all(chunk.acl != "hr_restricted" for chunk, _ in hits)


def test_empty_question_is_handled(pipeline):
    answer = pipeline.answer("   ", get_user("alice"))
    assert answer.abstained


def test_empty_index_does_not_crash():
    pipe = RAGPipeline(store=VectorStore())
    answer = pipe.answer("anything at all?", get_user("alice"))
    assert answer.abstained
    assert "No documents" in answer.text
