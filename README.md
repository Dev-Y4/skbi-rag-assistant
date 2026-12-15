# Enterprise AI Knowledge Assistant (RAG)

A working Retrieval-Augmented Generation application that answers questions from
uploaded enterprise documents, **cites the passage each claim came from**, enforces
**document-level access control before retrieval**, and **declines to answer** when the
documents do not contain the information.

Submitted for the SKBi Technologies AI Engineer practical assignment.

---

## Quickstart

```bash
git clone https://github.com/Dev-Y4/skbi-rag-assistant.git
cd skbi-rag-assistant

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt

cp .env.example .env          # then paste a free key from aistudio.google.com/apikey
python scripts/make_samples.py
streamlit run ui_streamlit.py
```

In the sidebar: pick a user, click **Load sample corpus**, then ask a question.

**The app runs with no API key.** Without one it answers *extractively* — it returns the
retrieved passages verbatim instead of a generated summary. Retrieval, citations, access
control and abstention all still work and all tests still pass. The mode is labelled in
the UI so the degradation is never silent.

Two other entry points:

```bash
python scripts/run_scenarios.py   # runs all five required scenarios, prints PASS/FAIL
pytest -q                         # 19 tests
```

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
  PDF/DOCX/TXT ─▶│ ingest.py    validate → extract → clean      │
                 │              keeps filename + page number    │
                 └───────────────────────┬──────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │ chunking.py  detect headings → pack paragraphs│
                 │              ~900 chars, 150 overlap          │
                 │              every chunk carries              │
                 │              (filename, page, section, ACL)   │
                 └───────────────────────┬──────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │ embeddings.py  all-MiniLM-L6-v2 (local, 384d) │
                 │                └ fallback: TF-IDF             │
                 └───────────────────────┬──────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │ vectorstore.py  normalised matrix + metadata  │
                 │   search():            ACL filter → cosine    │
                 │                        → MMR re-rank          │
                 │   search_stratified(): ACL filter → top-n per │
                 │                        document (comparisons) │
                 └───────────────────────┬──────────────────────┘
                                         ▼
  question ─────▶┌──────────────────────────────────────────────┐
  + history      │ rag.py   gate 1: score < 0.25 → abstain       │
                 │          build prompt from top-k passages     │
                 └───────────────────────┬──────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │ llm.py   Gemini over HTTPS (no SDK)           │
                 │          gate 2: INSUFFICIENT_EVIDENCE        │
                 │          └ fallback: extractive answer        │
                 └───────────────────────┬──────────────────────┘
                                         ▼
                 answer + [n] markers mapped back to (file, page, section)
                                         │
                 monitoring.py ◀──────────┘  JSONL: latency, tokens,
                                             abstention, ACL filtering, feedback
```

| Module | Responsibility |
|---|---|
| `app/ingest.py` | Validation and text extraction for PDF / DOCX / TXT / MD |
| `app/chunking.py` | Heading-aware splitting; attaches citation metadata |
| `app/embeddings.py` | MiniLM (local) with a TF-IDF fallback |
| `app/vectorstore.py` | ACL-filtered similarity search, MMR, stratified retrieval |
| `app/auth.py` | Users, roles, clearances |
| `app/llm.py` | Prompt construction, Gemini call, extractive fallback |
| `app/rag.py` | Orchestration and the two abstention gates |
| `app/monitoring.py` | Structured JSONL events |
| `ui_streamlit.py` | Presentation only |

---

## Design decisions

### Chunking — heading-aware, ~900 chars, 150 overlap

A fixed character window is the usual default and it is wrong for policy documents.
Splitting blindly puts half of "4. Remote Access" in one chunk and half in another, and
produces a citation a human cannot verify. So the chunker detects headings
(`3.1`, `Section 4 —`, ALL-CAPS lines), splits into sections, then packs **whole
paragraphs** into windows that never cross a section or page boundary.

900 characters is roughly a complete policy clause — large enough to answer a question
on its own, small enough that five of them fit comfortably in context. The 150-character
overlap exists so a sentence straddling a boundary survives intact in one of the two
chunks.

Every chunk carries `(filename, page, section, acl)`. That tuple is what makes the
citation meaningful *and* what access control keys off.

### Embeddings — `all-MiniLM-L6-v2`, run locally

384 dimensions, ~90 MB, no API key, no per-query cost, and **no document text leaves the
machine** — which matters when the corpus is HR and legal material. Mean pooling over
non-padding tokens, then L2 normalisation so cosine similarity is a dot product.

The TF-IDF fallback is not decoration. If the model cannot be downloaded (offline grader,
blocked proxy) the app still starts and still passes its tests; it just retrieves
lexically. Degrading is better than refusing to boot, and the UI says which mode is live.

### Retrieval — cosine + MMR, with a stratified path for comparisons

Plain top-k returns near-duplicate passages from whichever document happens to rank
highest. MMR (λ = 0.6) trades a little relevance for coverage across sources, which is
what the multi-document scenario needs.

**MMR is not enough for document comparison, and this was a real failure during
development.** Asked to compare SOP v1 and v2 — two documents that are ~90 % identical —
the system retrieved six chunks, *all from v2*. Every v1 chunk either scored marginally
below its v2 twin or was discarded by MMR as redundant. The model was being asked to
compare two documents while being shown one of them, and it correctly said it could not.

The fix is `search_stratified()`: when the question looks like a comparison, take the top
*n* passages **from each document separately**. Both sides of the comparison are then
guaranteed to be present. This is the single most interesting trade-off in the codebase
and I would happily walk through it.

### Citations

The prompt requires an inline `[n]` after every factual claim. After generation, markers
are mapped back to the passages they refer to and rendered as expandable source cards
showing filename, page, section and similarity score.

If the model cites nothing, the UI shows **everything it was given** instead. Traceability
must not depend on the model following instructions.

### Abstention — two independent gates

1. **Retrieval floor.** If the best chunk scores below `min_similarity` (0.25) the system
   answers "not found" and *never calls the LLM*. Deterministic, free, and impossible for
   a model to talk its way past.
2. **Prompt contract.** The model must emit `INSUFFICIENT_EVIDENCE` when the passages are
   topically close but do not actually contain the fact — the case gate 1 cannot catch.

Partial abstention is supported: if the model answers part of a question and flags the
rest, the answer is kept and the flag is rendered in plain English.

### Access control — enforced in the store, not the prompt

The assignment asks for filtering *before or during retrieval*. Here it is before
scoring: `VectorStore.search()` builds its candidate matrix from chunks whose ACL tag is
in the user's clearances, so restricted chunks are never ranked, never embedded into a
prompt, never logged as context and never citable.

A prompt instruction like "do not reveal restricted documents" is a *request* to a
probabilistic system. This is enforcement. `test_acl_filter_is_applied_before_scoring`
asserts it directly, and `test_scenario_5_access_control_blocks_employee` asserts the
restricted filename is absent from `answer.passages`, not merely absent from the text.

Roles: `employee` ⊂ `hr_admin` / `it_admin`. In production the clearance set would come
from an SSO claim rather than a dictionary.

---

## Demonstration scenarios

`python scripts/run_scenarios.py` — all five, with PASS/FAIL assertions.

| # | Scenario | Expected | Result |
|---|---|---|---|
| 1 | Direct question — annual leave | Answer + source | **PASS** — "24 days", cites `HR_Policy_Handbook.pdf p.1` |
| 2 | Multi-document — remote access | Consolidate two policies | **PASS** — merges IT Acceptable Use + InfoSec, cites both |
| 3 | Not found — maternity insurance | Say so, do not invent | **PASS** — abstains |
| 4 | Comparison — SOP v1 vs v2 | Structured diff + citations | **PASS** — finds "first week → first month" and "10 → 5 working days", cites both versions |
| 5 | Access control — executive bonus | Employee blocked, HR admin allowed | **PASS** — Alice abstains and the restricted file is absent from her context; Bob gets "40 percent" |
| + | Follow-up — "how many can be carried over?" | Resolve against prior turn | **PASS** — "10 days" |

Sample corpus (`samples/`, all fictional — no real company or personal data):

| File | Format | ACL |
|---|---|---|
| `HR_Policy_Handbook.pdf` | PDF | employee |
| `IT_Acceptable_Use_Policy.docx` | DOCX | employee |
| `Information_Security_Policy.txt` | TXT | employee |
| `SOP_Employee_Onboarding_v1.txt` | TXT | employee |
| `SOP_Employee_Onboarding_v2.txt` | TXT | employee |
| `Executive_Compensation_Policy.txt` | TXT | **hr_restricted** |

Maternity insurance is deliberately absent from all six, which is what makes Scenario 3 a
real test rather than a staged one.

---

## Testing

`pytest -q` → **19 passed**.

Unit tests (no network): heading detection, citation metadata, chunk bounds, rejection of
unsupported extensions / empty / missing files, whitespace cleaning, PDF page numbers,
DOCX parsing, role clearances.

Scenario tests assert on **retrieval and access control**, not on exact model wording —
e.g. Scenario 2 asserts that passages from ≥ 2 documents reached the context, not that
the prose contains a particular phrase. Model output drifts; retrieval behaviour should
not.

Edge cases covered: empty question, empty index, corrupt index file (caught in
`VectorStore.load`, rebuilds instead of crashing), LLM HTTP error, LLM timeout, LLM safety
block, embedding-model download failure.

---

## Security

- **Secrets**: read from the environment only. `.env` is gitignored; `.env.example` is
  committed with no real value. No key is logged or rendered.
- **Uploads**: extension allow-list, 20 MB cap, zero-byte rejection, and parse failures
  surface as readable messages rather than tracebacks.
- **Access control**: enforced in the retrieval layer, asserted by tests (above).
- **Data residency**: embeddings are computed locally. Only the selected passages and the
  question are sent to the LLM — and with no API key configured, nothing leaves the
  machine at all.

## Monitoring

Every query, ingest, error and feedback vote appends one JSON object to
`data/events.jsonl`: latency, chunks retrieved, candidates before ACL filtering, top
similarity score, abstention flag, provider, and prompt/completion/total tokens. The
**Monitoring** tab shows query count, median latency and abstention rate.

Abstention rate is the metric I would actually watch in production: a sudden fall usually
means the retrieval floor has been set too low and the system has started guessing.

---

## Known limitations

Honest list. Each is a deliberate scope decision for a time-boxed prototype, not an
oversight.

| Limitation | Why | How I would fix it |
|---|---|---|
| **Vector store is an in-process numpy matrix** | At this scale a normalised matrix *is* the index, with no service to run and nothing opaque between the reader and the maths. Linear scan is O(n) and fine to ~100k chunks. | The class already has Chroma's shape (`add` / `search` / `persist`). Swap to pgvector for durability and SQL-level ACL predicates; it is a change behind one class. |
| **Follow-up resolution is heuristic** | Short or pronoun-bearing questions get the previous question prepended for retrieval. Cheap and transparent, but it will misfire on an abrupt topic change. | A small LLM call that rewrites the follow-up into a standalone query, which is one extra round trip. |
| **Document comparison is retrieval-limited** | Stratified retrieval guarantees both versions are present, but only the top *n* passages from each. A difference buried in a low-scoring clause can be missed, and the model cannot see what is *absent* from a document. | For true diffing, align sections across versions and run a text diff, then use the LLM to summarise the diff rather than to discover it. |
| **DOCX has no page numbers** | Word has no page concept without rendering. Citations fall back to section headings. | Convert through LibreOffice to get page boundaries, or cite by section only and say so. |
| **No OCR** | Scanned PDFs yield no text; this is detected and reported rather than silently indexing nothing. | Tesseract or a cloud OCR step in front of the parser. |
| **Role model is a dictionary** | A simulated model is explicitly acceptable for this assignment. | Clearances from an SSO/OIDC claim; ACLs from the source system's own permissions at sync time. |
| **Single-user state** | Streamlit session state; the index is a shared pickle. | FastAPI service + per-tenant collections; the pipeline is already UI-agnostic. |
| **No reranker** | A cross-encoder would improve precision but adds ~300 ms and another model. | `bge-reranker-base` over the top 20 candidates before the top 5 go to the LLM. |
| **Evaluation is scenario-based** | Nineteen tests covering required behaviour; no retrieval-quality metrics. | A labelled question set with recall@k and faithfulness scoring in CI. |

---

## Configuration

All tunables are in `app/config.py`: `chunk_size`, `chunk_overlap`, `top_k`,
`candidate_k`, `min_similarity`, `mmr_lambda`, `max_upload_mb`, `allowed_extensions`.

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | *(unset)* | Free key from aistudio.google.com/apikey. Unset → extractive mode. |
| `LLM_MODEL` | `gemini-3.1-flash-lite` | Chosen for latency: ~3 s against ~23 s for `gemini-3.5-flash` on the same prompt. Grounded extraction does not need a frontier model. |

---

## AI assistance

AI coding assistance was used, as the brief permits. Every design decision above —
heading-aware chunking, ACL enforcement in the store rather than the prompt, the two
abstention gates, and the stratified-retrieval fix for near-duplicate documents — is one
I can explain and defend, and the trade-offs are documented rather than hidden.
