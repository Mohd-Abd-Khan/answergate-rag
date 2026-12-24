"""Ad-hoc smoke test per the setup checklist. Not part of the pipeline; safe to delete.

    python smoke_test.py             # full check - calls Groq for the answerable questions
    python smoke_test.py --offline   # no external API call at all

The default is unchanged. `--offline` exists because the answerable questions in the full
run go through the LLM, and there are contexts - CI, an evaluation run, anywhere without a
key - where the useful question is narrower: does the assistant load, does retrieval land on
the right document, and does the calibrated gate refuse an out-of-scope question *before*
reaching the model? All three are answerable without spending a request, because the refusal
path in 07_prompting.py returns before the client is ever constructed.
"""
import _bootstrap  # noqa: F401
import argparse
from importlib import import_module

assistant_mod = import_module("09_assistant")

STEP_WORDS = ("log in", "navigate", "select", "click", "go to")


def check(label, cond):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {label}")
    return cond


def has_steps(answer):
    return any(w in answer.lower() for w in STEP_WORDS)


def run_offline():
    """Everything that does not need the model: loading, retrieval, and the gate."""
    vectors = import_module("04_vector_representation")
    context_mod = import_module("06_retrieve_context")
    prompting = import_module("07_prompting")

    ok = True
    a = assistant_mod.Assistant(cache_enabled=False)
    print(f"Assistant loaded. chunks={len(a.index)}  corpus={a.index.version}")
    print(f"ABSTAIN_FLOOR={prompting.ABSTAIN_FLOOR}\n")

    ok &= check("index is not empty", len(a.index) > 0)
    ok &= check("corpus version is set", bool(a.index.version) and a.index.version != "unknown")

    pkg = context_mod.build_context(a.index, "how do I cancel my order")
    top = pkg["sources"][0] if pkg["sources"] else {}
    print(f"Q1: 'how do I cancel my order' -> doc {top.get('document_id')} "
          f"({top.get('title')}) score {pkg['top_score']:.4f}")
    ok &= check("Q1: at least one source", len(pkg["sources"]) >= 1)
    ok &= check("Q1: top document is Cancel Order", top.get("title") == "Cancel Order")
    ok &= check("Q1: clears the abstention floor", pkg["top_score"] >= prompting.ABSTAIN_FLOOR)

    pkg3 = context_mod.build_context(a.index, "how do I get a refund")
    top3 = pkg3["sources"][0] if pkg3["sources"] else {}
    print(f"Q3: 'how do I get a refund' -> doc {top3.get('document_id')} "
          f"({top3.get('title')}) score {pkg3['top_score']:.4f}")
    ok &= check("Q3: retrieves a refund document",
                "Refund" in str(top3.get("title", "")))
    ok &= check("Q3: resolves to a different document than Q1",
                top3.get("document_id") != top.get("document_id"))

    # The gate must fire before any client is constructed, so this makes no API call.
    res = prompting.answer_question(a.index, "what is the capital of australia")
    print(f"Q4: 'what is the capital of australia' -> gated={res['gated']} "
          f"score {res['pkg']['top_score']:.4f}")
    ok &= check("Q4: out-of-scope is gated before the model", res["gated"] is True)
    ok &= check("Q4: out-of-scope is not answerable", res["answerable"] is False)
    ok &= check("Q4: no sources were sent", res["source_ids"] == [])

    print("\n" + ("ALL OFFLINE CHECKS PASSED" if ok else "SOME OFFLINE CHECKS FAILED"))
    return ok


def run_full():
    ok = True

    a = assistant_mod.Assistant()
    print("Assistant loaded.\n")

    r1 = a.ask("how do I cancel my order", session_id="s1")
    print("Q1:", r1["question"])
    print(" ->", {k: r1[k] for k in ("answered", "cached", "confidence", "retrieval_score")})
    print(" answer:", r1["answer"])
    ok &= check("Q1: answered is True", r1["answered"] is True)
    ok &= check("Q1: at least one source", len(r1["sources"]) >= 1)
    ok &= check("Q1: cached is False (first time)", r1["cached"] is False)
    ok &= check("Q1: answer contains real steps, not filler", has_steps(r1["answer"]))

    r2 = a.ask("I want to cancel an order", session_id="s2")
    print("\nQ2:", r2["question"])
    print(" ->", {k: r2[k] for k in ("answered", "cached", "confidence", "cache_similarity")})
    print(" answer:", r2["answer"])
    ok &= check("Q2: paraphrase HITS the cache (same top doc)", r2["cached"] is True)
    ok &= check("Q2: answer contains real steps, not filler", has_steps(r2["answer"]))

    r3 = a.ask("how do I get a refund", session_id="s3")
    print("\nQ3:", r3["question"])
    print(" ->", {k: r3[k] for k in ("answered", "cached", "confidence")})
    ok &= check("Q3: different question does NOT hit the cache", r3["cached"] is False)
    ok &= check("Q3: answered is True", r3["answered"] is True)

    r4 = a.ask("what is the capital of australia", session_id="s4")
    print("\nQ4:", r4["question"])
    print(" ->", {k: r4[k] for k in ("answered", "cached", "confidence", "gated")})
    ok &= check("Q4: out-of-scope refused (answered is False)", r4["answered"] is False)
    ok &= check("Q4: answer is the refusal text", r4["answer"] == assistant_mod.REFUSAL)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true",
                    help="skip the checks that require a Groq call")
    args = ap.parse_args()
    ok = run_offline() if args.offline else run_full()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
