"""Document-level retrieval and context evaluation against the held-out ground truth.

    python eval/evaluate_retrieval.py --split dev  --mode full
    python eval/evaluate_retrieval.py --split test --mode full

Retrieval metrics come from `hybrid_search()` directly, never from `build_context()`.
build_context expands the winning documents and re-ranks the extra chunks with the
cross-encoder, so in dense/bm25/rrf mode its ordering mixes two different score scales and a
mode ablation run through it would be comparing nothing meaningful. Context metrics are a
separate pass that does use build_context, because that is the thing being measured there.

Strict correctness is the official number: the retrieved document id equals the expected
one. Lenient correctness also accepts a same-category sibling and is reported separately and
labelled diagnostic_only - `check_invoice` answered with `get_invoice` is a different kind of
event from `check_invoice` answered with `track_order`, and collapsing them hides which one
is happening.

Chunk-level recall and section accuracy are deliberately absent: V1 has no chunk or section
labels, so those numbers cannot be computed honestly.

No LLM is called and no semantic cache is constructed anywhere in this file.
"""
import argparse
import collections
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _evalcommon as C  # noqa: E402  - puts the repository root on sys.path

import _bootstrap  # noqa: F401,E402  - must precede chromadb, which arrives with 04 below

vectors = import_module("04_vector_representation")
context_mod = import_module("06_retrieve_context")

MODES = ("dense", "bm25", "rrf", "full")
K_VALUES = (1, 3, 5)


def load_positives(split):
    path = C.EVAL_DIR / f"retrieval_ground_truth_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(C.ROOT)}. "
                         f"Run: python eval/export_ground_truth.py")
    records = C.read_jsonl(path)
    bad = [r["query_id"] for r in records if r["split"] != split]
    if bad:
        raise SystemExit(f"{len(bad)} record(s) in {path.name} are not labelled {split!r}")
    return records, path


def rank_of(ranked_ids, gold_set):
    for i, did in enumerate(ranked_ids, 1):
        if did in gold_set:
            return i
    return None


def evaluate_query(index, rec, mode, k):
    started = time.perf_counter()
    docs = vectors.hybrid_search(index, rec["question"], k=k, mode=mode)
    retrieval_ms = 1000 * (time.perf_counter() - started)

    ranked = [d["document_id"] for d in docs]
    gold = rec["expected_document_id"]
    lenient_gold = {gold} | set(rec["sibling_document_ids"])

    strict_rank = rank_of(ranked, {gold})
    lenient_rank = rank_of(ranked, lenient_gold)

    started = time.perf_counter()
    pkg = context_mod.build_context(index, rec["question"])
    context_ms = 1000 * (time.perf_counter() - started)

    ctx_docs = [s["document_id"] for s in pkg["sources"]]
    n_from_gold = sum(1 for d in ctx_docs if d == gold)
    context_recall = int(gold in ctx_docs)
    context_precision = (n_from_gold / len(ctx_docs)) if ctx_docs else 0.0

    row = dict(
        query_id=rec["query_id"],
        question=rec["question"],
        expected_intent=rec["expected_intent"],
        expected_document_id=gold,
        expected_category=rec["expected_category"],
        sibling_document_ids=rec["sibling_document_ids"],
        retrieved_document_ids=ranked,
        retrieved_chunk_ids=[d["chunk_id"] for d in docs],
        retrieved_scores=[round(float(d["score"]), 6) for d in docs],
        retrieved_intents=[index.by_id[d["chunk_id"]].get("intent") for d in docs],
        strict_rank=strict_rank,
        lenient_rank=lenient_rank,
        mrr=round(1.0 / strict_rank, 6) if strict_rank else 0.0,
        lenient_mrr=round(1.0 / lenient_rank, 6) if lenient_rank else 0.0,
        category_hit_at_1=int(bool(ranked) and ranked[0] in lenient_gold),
        context_document_ids=ctx_docs,
        context_chunk_ids=[s["chunk_id"] for s in pkg["sources"]],
        context_sections=[s["section"] for s in pkg["sources"]],
        context_recall=context_recall,
        context_precision=round(context_precision, 6),
        n_context_sources=len(pkg["sources"]),
        top_score=round(float(pkg["top_score"]), 6),
        used_tokens=pkg["used_tokens"],
        stale_blocked=pkg["stale_blocked"],
        latency_ms=round(retrieval_ms + context_ms, 2),
        retrieval_latency_ms=round(retrieval_ms, 2),
        context_latency_ms=round(context_ms, 2),
        flags=rec.get("flags", ""),
        duplicate_row_count=rec.get("duplicate_row_count", 1),
    )
    for k_val in K_VALUES:
        row[f"strict_hit_at_{k_val}"] = int(strict_rank is not None and strict_rank <= k_val)
        row[f"lenient_hit_at_{k_val}"] = int(lenient_rank is not None and lenient_rank <= k_val)
    return row


def summarise(rows, k):
    def mean(key):
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0

    strict = {f"hit_rate_at_{kv}": mean(f"strict_hit_at_{kv}") for kv in K_VALUES}
    strict["mrr"] = mean("mrr")
    strict["recall_at_5"] = strict["hit_rate_at_5"]  # single gold document: identical by construction
    strict["category_accuracy_at_1"] = mean("category_hit_at_1")

    lenient = {f"hit_rate_at_{kv}": mean(f"lenient_hit_at_{kv}") for kv in K_VALUES}
    lenient["mrr"] = mean("lenient_mrr")

    context = dict(
        document_context_recall=mean("context_recall"),
        document_context_precision=mean("context_precision"),
        mean_number_of_sources=mean("n_context_sources"),
        mean_context_tokens=mean("used_tokens"),
        stale_blocked_count=int(sum(r["stale_blocked"] for r in rows)),
        no_context_rate=round(sum(1 for r in rows if r["n_context_sources"] == 0) / len(rows), 4)
        if rows else 0.0,
        mean_top_score=mean("top_score"),
    )

    cis = {
        "hit_rate_at_1": C.bootstrap_ci([r["strict_hit_at_1"] for r in rows]),
        "hit_rate_at_3": C.bootstrap_ci([r["strict_hit_at_3"] for r in rows]),
        "hit_rate_at_5": C.bootstrap_ci([r["strict_hit_at_5"] for r in rows]),
        "mrr": C.bootstrap_ci([r["mrr"] for r in rows]),
        "document_context_recall": C.bootstrap_ci([r["context_recall"] for r in rows]),
    }

    by_intent = collections.defaultdict(list)
    for r in rows:
        by_intent[r["expected_intent"]].append(r)
    per_intent = {
        intent: dict(n=len(items),
                     hit_rate_at_1=round(sum(i["strict_hit_at_1"] for i in items) / len(items), 4),
                     hit_rate_at_3=round(sum(i["strict_hit_at_3"] for i in items) / len(items), 4),
                     mrr=round(sum(i["mrr"] for i in items) / len(items), 4),
                     document_context_recall=round(
                         sum(i["context_recall"] for i in items) / len(items), 4))
        for intent, items in sorted(by_intent.items())}

    return strict, lenient, context, cis, per_intent


def error_rows(rows):
    out = []
    for r in rows:
        if r["strict_hit_at_1"]:
            continue
        top = r["retrieved_document_ids"][0] if r["retrieved_document_ids"] else None
        top_intent = r["retrieved_intents"][0] if r["retrieved_intents"] else None
        out.append(dict(
            query_id=r["query_id"], question=r["question"],
            expected_intent=r["expected_intent"],
            expected_document_id=r["expected_document_id"],
            retrieved_top_document_id=top, retrieved_top_intent=top_intent,
            sibling_miss=int(top in r["sibling_document_ids"]) if top else 0,
            strict_rank=r["strict_rank"], lenient_rank=r["lenient_rank"],
            top_score=r["top_score"], context_recall=r["context_recall"],
            flags=r["flags"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--mode", choices=MODES, default="full")
    ap.add_argument("--k", type=int, default=None,
                    help="documents retrieved per query (default: TOP_K from 04)")
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N queries")
    args = ap.parse_args()

    k = args.k or vectors.TOP_K
    records, gt_path = load_positives(args.split)
    if args.limit:
        records = records[:args.limit]
        print(f"WARNING: --limit {args.limit}; this run is for debugging only.")

    index = vectors.Index()
    if len(index) == 0:
        raise SystemExit("Empty store. Run: python 05_create_chroma_store.py --reset")

    corpus_version = index.version
    stale = {r["corpus_version"] for r in records if r.get("corpus_version")} - {corpus_version}
    if stale:
        raise SystemExit(f"Ground truth was exported against {sorted(stale)} but the store is "
                         f"{corpus_version}. Re-run eval/export_ground_truth.py.")

    documents = C.load_documents()
    intent_doc = C.intent_to_document(documents)
    missing = {r["expected_document_id"] for r in records} - set(intent_doc.values())
    if missing:
        raise SystemExit(f"Ground truth references documents not in documents.json: {missing}")

    print(f"split {args.split} | mode {args.mode} | k={k} | {len(records)} queries | "
          f"corpus {corpus_version}", flush=True)

    t0 = time.perf_counter()
    rows = []
    for i, rec in enumerate(records, 1):
        rows.append(evaluate_query(index, rec, args.mode, k))
        if i % 100 == 0 or i == len(records):
            print(f"  {i}/{len(records)}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    strict, lenient, context, cis, per_intent = summarise(rows, k)

    stem = f"retrieval_{args.split}_{args.mode}"
    per_query_path = C.RESULTS_DIR / f"{stem}_per_query.jsonl"
    summary_path = C.RESULTS_DIR / f"{stem}_summary.json"
    errors_path = C.RESULTS_DIR / f"{stem}_errors.csv"

    C.write_jsonl(per_query_path, rows)
    errs = error_rows(rows)
    C.write_csv(errors_path,
                ["query_id", "question", "expected_intent", "expected_document_id",
                 "retrieved_top_document_id", "retrieved_top_intent", "sibling_miss",
                 "strict_rank", "lenient_rank", "top_score", "context_recall", "flags"],
                errs)

    summary = dict(
        created_at_utc=C.utc_now(),
        git_commit=C.git_commit(),
        split=args.split,
        mode=args.mode,
        k=k,
        query_count=len(rows),
        official=bool(args.mode == "full" and not args.limit),
        strict_metrics=strict,
        lenient_metrics_diagnostic_only=lenient,
        lenient_note="diagnostic_only - a same-category sibling counts as correct. "
                     "The strict metrics are the official result.",
        context_metrics=context,
        confidence_intervals_95=cis,
        bootstrap=dict(seed=C.BOOTSTRAP_SEED, n_boot=2000, method="percentile"),
        per_intent=per_intent,
        chunk_level_metrics="not computed - V1 has no chunk labels",
        section_level_metrics="not computed - V1 has no section labels",
        error_count=len(errs),
        corpus_version=corpus_version,
        chunks_indexed=len(index),
        semantic_cache_used=False,
        external_llm_called=False,
        retrieval_source="04_vector_representation.hybrid_search()",
        context_source="06_retrieve_context.build_context()",
        **C.runtime_config(),
        ground_truth_file=str(gt_path.relative_to(C.ROOT).as_posix()),
        ground_truth_sha256=C.sha256_file(gt_path),
        source_csv_sha256=C.dataset_sha256(),
        split_manifest_sha256=C.sha256_file(C.SPLIT_MANIFEST_PATH),
        elapsed_seconds=round(elapsed, 1),
        mean_latency_ms=round(sum(r["latency_ms"] for r in rows) / len(rows), 2) if rows else 0,
        limited_to=args.limit,
    )
    C.write_json(summary_path, summary)

    print("\n" + "=" * 62)
    print(f"STRICT (official)   split={args.split} mode={args.mode}")
    print(f"  Hit@1 {strict['hit_rate_at_1']:.4f}  CI {cis['hit_rate_at_1']}")
    print(f"  Hit@3 {strict['hit_rate_at_3']:.4f}  CI {cis['hit_rate_at_3']}")
    print(f"  Hit@5 {strict['hit_rate_at_5']:.4f}  CI {cis['hit_rate_at_5']}")
    print(f"  MRR   {strict['mrr']:.4f}  CI {cis['mrr']}")
    print(f"  Category Accuracy@1 {strict['category_accuracy_at_1']:.4f}")
    print(f"LENIENT (diagnostic only)")
    print(f"  Hit@1 {lenient['hit_rate_at_1']:.4f}   Hit@3 {lenient['hit_rate_at_3']:.4f}   "
          f"MRR {lenient['mrr']:.4f}")
    print(f"CONTEXT")
    print(f"  document context recall    {context['document_context_recall']:.4f}  "
          f"CI {cis['document_context_recall']}")
    print(f"  document context precision {context['document_context_precision']:.4f}")
    print(f"  mean sources {context['mean_number_of_sources']:.2f}   "
          f"mean tokens {context['mean_context_tokens']:.0f}   "
          f"no-context rate {context['no_context_rate']:.4f}   "
          f"stale blocked {context['stale_blocked_count']}")
    print("=" * 62)
    print(f"saved: {per_query_path.relative_to(C.ROOT)}")
    print(f"saved: {summary_path.relative_to(C.ROOT)}")
    print(f"saved: {errors_path.relative_to(C.ROOT)}  ({len(errs)} Hit@1 misses)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
