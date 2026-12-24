"""Answerability evaluation on the untouched test split.

    python eval/evaluate_answerability.py --split test

Positive class = the system answers an answerable question. The decision is exactly the one
07_prompting.py makes before it calls the model:

    build_context(index, question)["top_score"] >= ABSTAIN_FLOOR

so this measures the deployed gate, not a reconstruction of it. No LLM is called and no
semantic cache is constructed - the cache would let one query's stored answer decide another
query's outcome and the result would depend on evaluation order.

The threshold is *loaded*, never fitted. It comes from the persisted dev calibration summary
and is cross-checked against the environment; if the two disagree the run aborts rather than
quietly reporting a number produced by an unknown cut-off. Nothing in this file looks at test
scores before the threshold is fixed.
"""
import argparse
import collections
import os
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _evalcommon as C  # noqa: E402  - puts the repository root on sys.path

import _bootstrap  # noqa: F401,E402  - must precede chromadb, which arrives with 04 below

vectors = import_module("04_vector_representation")
context_mod = import_module("06_retrieve_context")

DEV_SUMMARY_PATH = C.RESULTS_DIR / "abstention_dev_summary.json"
TOLERANCE = 1e-6


def resolve_threshold(require_env_match=True):
    """Dev-calibrated value is authoritative; the environment must agree with it."""
    if not DEV_SUMMARY_PATH.exists():
        raise SystemExit(
            f"Missing {DEV_SUMMARY_PATH.relative_to(C.ROOT)}.\n"
            "The test set must never be scored with an uncalibrated threshold. "
            "Run: python calibrate.py")
    summary = C.read_json(DEV_SUMMARY_PATH)
    if summary.get("split") != "dev":
        raise SystemExit("The calibration summary is not a dev result; refusing to use it.")
    if summary.get("limited_to"):
        raise SystemExit("The calibration summary came from a --limit debug run. "
                         "Re-run: python calibrate.py")
    threshold = float(summary["selected_abstain_floor"])

    from dotenv import load_dotenv

    load_dotenv(C.ROOT / ".env")
    env_raw = os.getenv("ABSTAIN_FLOOR")
    env_value = float(env_raw) if env_raw not in (None, "") else None

    if require_env_match:
        if env_value is None:
            raise SystemExit("ABSTAIN_FLOOR is not set in the environment. Run: python calibrate.py")
        if abs(env_value - threshold) > TOLERANCE:
            raise SystemExit(
                f"ABSTAIN_FLOOR mismatch: environment {env_value} vs dev calibration "
                f"{threshold} ({DEV_SUMMARY_PATH.name}). The deployed gate and the evaluated "
                f"gate must be the same number. Re-run python calibrate.py.")
    return threshold, env_value, summary


def load_sets(split):
    pos_path = C.EVAL_DIR / f"retrieval_ground_truth_{split}.jsonl"
    neg_path = C.EVAL_DIR / f"out_of_scope_ground_truth_{split}.jsonl"
    for path in (pos_path, neg_path):
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(C.ROOT)}")
    positives, negatives = C.read_jsonl(pos_path), C.read_jsonl(neg_path)
    for rec in positives + negatives:
        if rec["split"] != split:
            raise SystemExit(f"{rec['query_id']} is not a {split} record")
    return positives, negatives, pos_path, neg_path


def score(index, records, label):
    rows = []
    t0 = time.perf_counter()
    for i, rec in enumerate(records, 1):
        started = time.perf_counter()
        pkg = context_mod.build_context(index, rec["question"])
        rows.append(dict(
            query_id=rec["query_id"],
            question=rec["question"],
            answerable=bool(rec["answerable"]),
            expected_intent=rec.get("expected_intent"),
            expected_document_id=rec.get("expected_document_id"),
            oos_type=rec.get("oos_type"),
            nearest_intent=rec.get("nearest_intent"),
            flags=rec.get("flags", ""),
            top_score=round(float(pkg["top_score"]), 6),
            top_document_id=pkg["sources"][0]["document_id"] if pkg["sources"] else None,
            n_sources=len(pkg["sources"]),
            used_tokens=pkg["used_tokens"],
            stale_blocked=pkg["stale_blocked"],
            latency_ms=round(1000 * (time.perf_counter() - started), 2),
        ))
        if i % 100 == 0 or i == len(records):
            print(f"  {label}: {i}/{len(records)}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def confusion(rows):
    tp = sum(1 for r in rows if r["answerable"] and r["predicted_answerable"])
    fn = sum(1 for r in rows if r["answerable"] and not r["predicted_answerable"])
    fp = sum(1 for r in rows if not r["answerable"] and r["predicted_answerable"])
    tn = sum(1 for r in rows if not r["answerable"] and not r["predicted_answerable"])
    return tp, fp, tn, fn


def breakdown(rows, key_fn):
    out = collections.defaultdict(lambda: dict(n=0, correct=0, answered=0, scores=[]))
    for r in rows:
        for key in key_fn(r):
            cell = out[key]
            cell["n"] += 1
            cell["correct"] += int(r["correct"])
            cell["answered"] += int(r["predicted_answerable"])
            cell["scores"].append(r["top_score"])
    return {k: dict(n=v["n"], accuracy=round(v["correct"] / v["n"], 4),
                    answered=v["answered"],
                    answer_rate=round(v["answered"] / v["n"], 4),
                    score=C.score_stats(v["scores"]))
            for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--limit", type=int, default=None, help="debug only")
    args = ap.parse_args()

    threshold, env_value, dev_summary = resolve_threshold()
    positives, negatives, pos_path, neg_path = load_sets(args.split)
    if args.limit:
        positives, negatives = positives[:args.limit], negatives[:args.limit]
        print(f"WARNING: --limit {args.limit}; debug run.")

    index = vectors.Index()
    if len(index) == 0:
        raise SystemExit("Empty store. Run: python 05_create_chroma_store.py --reset")
    corpus_version = index.version

    if dev_summary.get("corpus_version") != corpus_version:
        raise SystemExit(
            f"The threshold was calibrated on corpus {dev_summary.get('corpus_version')} but "
            f"the store is {corpus_version}. Re-calibrate before evaluating.")
    stale = {r["corpus_version"] for r in positives if r.get("corpus_version")} - {corpus_version}
    if stale:
        raise SystemExit(f"Ground truth was exported against {sorted(stale)}, store is "
                         f"{corpus_version}. Re-run eval/export_ground_truth.py.")

    print(f"split {args.split} | threshold {threshold:.4f} (from dev calibration) | "
          f"{len(positives)} positives + {len(negatives)} negatives | corpus {corpus_version}",
          flush=True)

    t0 = time.perf_counter()
    rows = score(index, positives, "positives") + score(index, negatives, "negatives")
    elapsed = time.perf_counter() - t0

    for r in rows:
        r["threshold"] = threshold
        r["predicted_answerable"] = bool(r["top_score"] >= threshold)
        r["correct"] = bool(r["predicted_answerable"] == r["answerable"])
        r["outcome"] = ("true_positive" if r["answerable"] and r["predicted_answerable"] else
                        "false_negative" if r["answerable"] else
                        "false_positive" if r["predicted_answerable"] else "true_negative")
        r["corpus_version"] = corpus_version

    tp, fp, tn, fn = confusion(rows)
    metrics = C.classification_metrics(tp, fp, tn, fn)

    pos_rows = [r for r in rows if r["answerable"]]
    neg_rows = [r for r in rows if not r["answerable"]]

    stem = f"answerability_{args.split}"
    per_query_path = C.RESULTS_DIR / f"{stem}_per_query.jsonl"
    summary_path = C.RESULTS_DIR / f"{stem}_summary.json"
    errors_path = C.RESULTS_DIR / f"{stem}_errors.csv"

    C.write_jsonl(per_query_path, rows)
    errors = [r for r in rows if not r["correct"]]
    C.write_csv(errors_path,
                ["query_id", "question", "answerable", "predicted_answerable", "outcome",
                 "top_score", "threshold", "expected_intent", "oos_type", "nearest_intent",
                 "top_document_id", "flags"],
                errors)

    summary = dict(
        created_at_utc=C.utc_now(),
        git_commit=C.git_commit(),
        split=args.split,
        threshold_used=threshold,
        threshold_source=str(DEV_SUMMARY_PATH.relative_to(C.ROOT).as_posix()),
        threshold_from_environment=env_value,
        threshold_tuned_here=False,
        threshold_note="loaded from the dev calibration and verified against the environment; "
                       "no test score influenced it",
        metrics=metrics,
        confusion_matrix=metrics["confusion_matrix"],
        positive_count=len(pos_rows),
        negative_count=len(neg_rows),
        positive_score_stats=C.score_stats([r["top_score"] for r in pos_rows]),
        negative_score_stats=C.score_stats([r["top_score"] for r in neg_rows]),
        confidence_intervals_95=dict(
            accuracy=C.bootstrap_ci([int(r["correct"]) for r in rows]),
            recall=C.bootstrap_ci([int(r["predicted_answerable"]) for r in pos_rows]),
            specificity=C.bootstrap_ci([int(not r["predicted_answerable"]) for r in neg_rows]),
        ),
        bootstrap=dict(seed=C.BOOTSTRAP_SEED, n_boot=2000, method="percentile"),
        results_by_oos_type=breakdown(neg_rows, lambda r: [r["oos_type"] or "unknown"]),
        results_by_intent=breakdown(pos_rows, lambda r: [r["expected_intent"]]),
        results_by_flag_letter=breakdown(pos_rows,
                                         lambda r: sorted(set(str(r["flags"]))) or ["none"]),
        error_count=len(errors),
        corpus_version=corpus_version,
        chunks_indexed=len(index),
        semantic_cache_used=False,
        external_llm_called=False,
        decision_rule="build_context(index, question)['top_score'] >= ABSTAIN_FLOOR",
        negative_annotation_status="auto_curated_unreviewed",
        **C.runtime_config(),
        positive_ground_truth_file=str(pos_path.relative_to(C.ROOT).as_posix()),
        negative_ground_truth_file=str(neg_path.relative_to(C.ROOT).as_posix()),
        positive_ground_truth_sha256=C.sha256_file(pos_path),
        negative_ground_truth_sha256=C.sha256_file(neg_path),
        source_csv_sha256=C.dataset_sha256(),
        split_manifest_sha256=C.sha256_file(C.SPLIT_MANIFEST_PATH),
        dev_calibration_sha256=C.sha256_file(DEV_SUMMARY_PATH),
        elapsed_seconds=round(elapsed, 1),
        limited_to=args.limit,
    )
    C.write_json(summary_path, summary)

    cm = metrics["confusion_matrix"]
    print("\n" + "=" * 62)
    print(f"ANSWERABILITY  split={args.split}  threshold={threshold:.4f} (dev-calibrated)")
    print(f"  accuracy {metrics['accuracy']:.4f}   balanced accuracy "
          f"{metrics['balanced_accuracy']:.4f}")
    print(f"  precision {metrics['precision']:.4f}   recall {metrics['recall']:.4f}   "
          f"f1 {metrics['f1']:.4f}")
    print(f"  false answer rate {metrics['false_answer_rate']:.4f}   "
          f"false refusal rate {metrics['false_refusal_rate']:.4f}")
    print(f"  confusion TP {cm['true_positive']} FP {cm['false_positive']} "
          f"TN {cm['true_negative']} FN {cm['false_negative']}")
    for k, v in summary["results_by_oos_type"].items():
        print(f"    {k:<24} refused {v['n'] - v['answered']}/{v['n']}   "
              f"median score {v['score']['median']:.4f}")
    print("=" * 62)
    print(f"saved: {per_query_path.relative_to(C.ROOT)}")
    print(f"saved: {summary_path.relative_to(C.ROOT)}")
    print(f"saved: {errors_path.relative_to(C.ROOT)}  ({len(errors)} errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
