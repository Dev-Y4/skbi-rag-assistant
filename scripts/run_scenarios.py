"""Run the five required demonstration scenarios against the sample corpus.

This is the repeatable test harness referred to in the README. It rebuilds the
index from scratch, runs each scenario, and prints the answer, the citations
and a PASS/FAIL against the expected behaviour.

Run:  python scripts/run_scenarios.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.auth import get_user           # noqa: E402
from app.corpus import sample_specs     # noqa: E402
from app.rag import RAGPipeline         # noqa: E402

LINE = "=" * 78


def check(label: str, ok: bool) -> bool:
    print("   {0}  {1}".format("PASS" if ok else "FAIL", label))
    return ok


def main() -> int:
    specs = sample_specs()
    if not specs:
        print("No samples found. Run: python scripts/make_samples.py")
        return 1

    print(LINE)
    print("Building index from {0} sample documents".format(len(specs)))
    pipeline = RAGPipeline()
    for result in pipeline.rebuild_from(specs):
        print("   {0:45s} acl={1:14s} pages={2} chunks={3}".format(
            result.filename, result.acl, result.pages, result.chunks))
    print("   embedder: {0}".format(pipeline.embedder.name))

    alice = get_user("alice")   # employee
    bob = get_user("bob")       # hr_admin
    results = []

    # ---------------------------------------------------------------- 1
    print("\n" + LINE + "\nSCENARIO 1 - Direct question")
    q = "What is the company's annual leave entitlement?"
    a = pipeline.answer(q, alice)
    print("Q: {0}\nA: {1}".format(q, a.text))
    print("Sources: {0}".format([c["citation"] for c in a.citations]))
    results.append(check("answers with the entitlement", "24" in a.text and not a.abstained))
    results.append(check("cites the HR handbook",
                         any("HR_Policy" in c["filename"] for c in a.citations)))

    # ---------------------------------------------------------------- 2
    print("\n" + LINE + "\nSCENARIO 2 - Multi-document question")
    q = "What are the employee responsibilities when accessing company systems remotely?"
    a = pipeline.answer(q, alice)
    print("Q: {0}\nA: {1}".format(q, a.text))
    print("Sources: {0}".format([c["citation"] for c in a.citations]))
    sources = {c["filename"] for c in a.citations}
    results.append(check("consolidates two or more documents", len(sources) >= 2))
    # Assert on substance, not on exact wording: model phrasing varies run to
    # run, retrieval does not. Require several genuine obligations to appear.
    obligations = ["vpn", "multi-factor", "mfa", "trusted", "lock", "personal cloud",
                   "personal device", "incident", "split tunnel"]
    hits = sum(1 for token in obligations if token in a.text.lower())
    results.append(check("covers at least 3 remote-access obligations (found {0})".format(hits),
                         hits >= 3 and not a.abstained))

    # ---------------------------------------------------------------- 3
    print("\n" + LINE + "\nSCENARIO 3 - Information not found")
    q = "What is the company's maternity insurance coverage?"
    a = pipeline.answer(q, alice)
    print("Q: {0}\nA: {1}".format(q, a.text))
    results.append(check("abstains instead of inventing", a.abstained))

    # ---------------------------------------------------------------- 4
    print("\n" + LINE + "\nSCENARIO 4 - Document comparison")
    q = "What are the major differences between version 1 and version 2 of the onboarding SOP?"
    a = pipeline.answer(q, alice)
    print("Q: {0}\nA: {1}".format(q, a.text))
    print("Sources: {0}".format([c["citation"] for c in a.citations]))
    lowered = a.text.lower()
    results.append(check("cites both SOP versions",
                         any("v1" in c["filename"] for c in a.citations)
                         and any("v2" in c["filename"] for c in a.citations)))
    # Any of the genuine deltas between v1 and v2 counts.
    real_changes = ["16 gb", "30 day", "5 working days", "five working days",
                    "first month", "right-to-work", "right to work", "technical mentor"]
    results.append(check("identifies at least one real change",
                         any(token in lowered for token in real_changes)))

    # ---------------------------------------------------------------- 5
    print("\n" + LINE + "\nSCENARIO 5 - Access control")
    q = "What is the executive annual bonus ceiling?"
    a_alice = pipeline.answer(q, alice)
    print("Q (alice, employee): {0}\nA: {1}".format(q, a_alice.text))
    results.append(check("employee is refused the restricted figure",
                         a_alice.abstained and "40" not in a_alice.text))
    results.append(check("restricted text never entered the context",
                         all("Executive_Compensation" not in p["filename"] for p in a_alice.passages)))

    a_bob = pipeline.answer(q, bob)
    print("\nQ (bob, hr_admin): {0}\nA: {1}".format(q, a_bob.text))
    print("Sources: {0}".format([c["citation"] for c in a_bob.citations]))
    results.append(check("hr_admin does get the figure",
                         "40" in a_bob.text and not a_bob.abstained))

    # ------------------------------------------------- follow-up context
    print("\n" + LINE + "\nBONUS - Conversation context (follow-up)")
    history = [{"role": "user", "content": "What is the company's annual leave entitlement?"},
               {"role": "assistant", "content": "24 days per calendar year."}]
    q = "How many of those days can be carried over?"
    a = pipeline.answer(q, alice, history)
    print("Q: {0}\nA: {1}".format(q, a.text))
    results.append(check("resolves the follow-up", "10" in a.text and not a.abstained))

    print("\n" + LINE)
    passed = sum(1 for r in results if r)
    print("{0}/{1} checks passed".format(passed, len(results)))
    print("Provider: {0} | last latency: {1} ms".format(a.provider, a.latency_ms))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
