"""Fit ABSTAIN_FLOOR on the dev split, and only on the dev split.

    python calibrate.py
    python calibrate.py --no-apply      # fit and save, but leave .env alone

The previous version sampled its answerable questions straight out of the raw CSV - the same
CSV that built the knowledge base - so the threshold was fitted on questions whose answers
were partly inside the index, and nothing was ever saved to show what it had chosen. Both
are fixed here: the positives come from eval/retrieval_ground_truth_dev.jsonl (held out
before a single document was distilled), the negatives from
eval/out_of_scope_ground_truth_dev.jsonl, and every score, every candidate threshold and the
full metric set are written to eval/results/.

The test split is never read here. Whatever this picks is frozen before the test set is
scored, which is the only way the final numbers mean anything.

No external LLM is called: the score being thresholded is the cross-encoder output that
06_retrieve_context.build_context() already returns. The semantic cache is not involved -
this module never constructs one.
"""
import _bootstrap  # noqa: F401

import argparse
import re
import sys
import time
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))

import _evalcommon as C  # noqa: E402

import numpy as np  # noqa: E402

vectors = import_module("04_vector_representation")
context_mod = import_module("06_retrieve_context")

ROOT = Path(__file__).resolve().parent
DEV_POSITIVES = C.EVAL_DIR / "retrieval_ground_truth_dev.jsonl"
DEV_NEGATIVES = C.EVAL_DIR / "out_of_scope_ground_truth_dev.jsonl"

PER_QUERY_PATH = C.RESULTS_DIR / "abstention_dev_per_query.jsonl"
SUMMARY_PATH = C.RESULTS_DIR / "abstention_dev_summary.json"
CANDIDATES_PATH = C.RESULTS_DIR / "abstention_threshold_candidates.csv"

ENV_PATH = ROOT / ".env"
ENV_EXAMPLE_PATH = ROOT / ".env.example"


def load_dev_sets():
    for path in (DEV_POSITIVES, DEV_NEGATIVES):
        if not path.exists():
            raise SystemExit(
                f"Missing {path.relative_to(ROOT)}.\n"
                "Run: python eval/export_ground_truth.py and "
                "python eval/generate_negative_ground_truth.py --force")
    positives = C.read_jsonl(DEV_POSITIVES)
    negatives = C.read_jsonl(DEV_NEGATIVES)

    for rec in positives:
        if rec["split"] != "dev":
            raise SystemExit(f"{rec['query_id']} is not a dev record; refusing to calibrate "
                             f"on anything but dev.")
    for rec in negatives:
        if rec["split"] != "dev":
            raise SystemExit(f"{rec['query_id']} is not a dev record.")
    return positives, negatives


def score_queries(index, records, label):
    """One retrieval per query. No LLM, no cache."""
    out = []
    t0 = time.perf_counter()
    for i, rec in enumerate(records, 1):
        started = time.perf_counter()
        pkg = context_mod.build_context(index, rec["question"])
        out.append(dict(
            query_id=rec["query_id"],
            question=rec["question"],
            answerable=bool(rec["answerable"]),
            expected_intent=rec.get("expected_intent"),
            expected_document_id=rec.get("expected_document_id"),
            oos_type=rec.get("oos_type"),
            nearest_intent=rec.get("nearest_intent"),
            flags=rec.get("flags", ""),
            top_score=round(float(pkg["top_score"]), 6),
            n_sources=len(pkg["sources"]),
            top_document_id=pkg["sources"][0]["document_id"] if pkg["sources"] else None,
            used_tokens=pkg["used_tokens"],
            stale_blocked=pkg["stale_blocked"],
            latency_ms=round(1000 * (time.perf_counter() - started), 2),
        ))
        if i % 100 == 0 or i == len(records):
            print(f"  {label}: {i}/{len(records)}  "
                  f"({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
    return out


def evaluate_threshold(pos_scores, neg_scores, t):
    tp = int((pos_scores >= t).sum())
    fn = int(len(pos_scores) - tp)
    fp = int((neg_scores >= t).sum())
    tn = int(len(neg_scores) - fp)
    return C.classification_metrics(tp, fp, tn, fn)


def select_threshold(pos_scores, neg_scores):
    """Max balanced accuracy; ties broken by lower FAR, then lower FRR, then higher threshold.

    The grid is every observed score plus one point above the maximum, so 'refuse
    everything' is a reachable candidate and the search cannot be trapped inside the
    positive range.
    """
    grid = np.unique(np.round(np.concatenate([pos_scores, neg_scores]), 4))
    grid = np.concatenate([grid, [round(float(grid.max()) + 1e-4, 4)]])

    rows, best, best_key = [], None, None
    for t in sorted(float(x) for x in grid):
        m = evaluate_threshold(pos_scores, neg_scores, t)
        rows.append(dict(threshold=round(t, 4), **{
            k: v for k, v in m.items() if k != "confusion_matrix"},
            true_positive=m["confusion_matrix"]["true_positive"],
            false_positive=m["confusion_matrix"]["false_positive"],
            true_negative=m["confusion_matrix"]["true_negative"],
            false_negative=m["confusion_matrix"]["false_negative"]))
        key = (-m["balanced_accuracy"], m["false_answer_rate"], m["false_refusal_rate"], -t)
        if best_key is None or key < best_key:
            best_key, best = key, (round(t, 4), m)
    return best[0], best[1], rows


def update_env_file(path, threshold):
    """Replace only the ABSTAIN_FLOOR line. Every other line, secrets included, is untouched."""
    line = f"ABSTAIN_FLOOR={threshold:.4f}"
    if not path.exists():
        return False, "missing"
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines()
    replaced = False
    for i, existing in enumerate(lines):
        if re.match(r"^\s*ABSTAIN_FLOOR\s*=", existing):
            lines[i] = line
            replaced = True
            break
    if not replaced:
        lines.append(line)
    updated = "\n".join(lines) + ("\n" if original.endswith("\n") or not original else "")
    if updated == original:
        return False, "unchanged"
    path.write_text(updated, encoding="utf-8")
    return True, "replaced" if replaced else "appended"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-apply", action="store_true",
                    help="fit and persist the result without touching .env / .env.example")
    ap.add_argument("--limit", type=int, default=None,
                    help="debug only: score at most N of each set. Never writes .env.")
    args = ap.parse_args()

    index = vectors.Index()
    if len(index) == 0:
        raise SystemExit("Empty store. Run 05_create_chroma_store.py --reset first.")

    corpus_version = index.version
    positives, negatives = load_dev_sets()

    stale = {r["corpus_version"] for r in positives if r.get("corpus_version")} - {corpus_version}
    if stale:
        raise SystemExit(
            f"The dev ground truth was exported against corpus version(s) {sorted(stale)} but "
            f"the store is {corpus_version}. Re-run eval/export_ground_truth.py.")

    if args.limit:
        positives, negatives = positives[:args.limit], negatives[:args.limit]
        print(f"WARNING: --limit {args.limit} is set. This run is for debugging; "
              f".env will not be updated.")

    pos_norm = {r["normalized_question"] for r in positives}
    neg_norm = {r["normalized_question"] for r in negatives}
    overlap = pos_norm & neg_norm
    if overlap:
        raise SystemExit(f"{len(overlap)} question(s) appear in both dev sets: "
                         f"{sorted(overlap)[:3]}")

    print(f"corpus version : {corpus_version}")
    print(f"chunks indexed : {len(index)}")
    print(f"scoring {len(positives)} answerable and {len(negatives)} out-of-scope dev "
          f"questions (no LLM, no cache)…", flush=True)

    t0 = time.perf_counter()
    pos_rows = score_queries(index, positives, "positives")
    neg_rows = score_queries(index, negatives, "negatives")
    elapsed = time.perf_counter() - t0

    pos_scores = np.array([r["top_score"] for r in pos_rows], dtype=float)
    neg_scores = np.array([r["top_score"] for r in neg_rows], dtype=float)

    threshold, metrics, candidate_rows = select_threshold(pos_scores, neg_scores)

    for row in pos_rows + neg_rows:
        row["predicted_answerable"] = bool(row["top_score"] >= threshold)
        row["correct"] = bool(row["predicted_answerable"] == row["answerable"])
        row["selected_abstain_floor"] = threshold
        row["corpus_version"] = corpus_version
    C.write_jsonl(PER_QUERY_PATH, pos_rows + neg_rows)

    C.write_csv(CANDIDATES_PATH,
                ["threshold", "balanced_accuracy", "accuracy", "precision", "recall", "f1",
                 "specificity", "false_answer_rate", "false_refusal_rate",
                 "true_positive", "false_positive", "true_negative", "false_negative",
                 "n_positive", "n_negative", "n_total"],
                candidate_rows)

    by_type = {}
    for row in neg_rows:
        bucket = by_type.setdefault(row["oos_type"], {"n": 0, "refused": 0, "scores": []})
        bucket["n"] += 1
        bucket["refused"] += int(not row["predicted_answerable"])
        bucket["scores"].append(row["top_score"])
    negatives_by_type = {
        k: dict(n=v["n"], refused=v["refused"],
                refusal_rate=round(v["refused"] / v["n"], 4),
                score=C.score_stats(v["scores"]))
        for k, v in sorted(by_type.items())}

    summary = dict(
        created_at_utc=C.utc_now(),
        git_commit=C.git_commit(),
        split="dev",
        selected_abstain_floor=threshold,
        selection_rule="max balanced accuracy; ties -> lower false answer rate, then lower "
                       "false refusal rate, then higher threshold",
        metrics=metrics,
        confusion_matrix=metrics["confusion_matrix"],
        positive_count=len(pos_rows),
        negative_count=len(neg_rows),
        positive_score_stats=C.score_stats(pos_scores),
        negative_score_stats=C.score_stats(neg_scores),
        negatives_by_oos_type=negatives_by_type,
        threshold_candidate_count=len(candidate_rows),
        corpus_version=corpus_version,
        chunks_indexed=len(index),
        semantic_cache_used=False,
        external_llm_called=False,
        score_source="06_retrieve_context.build_context(...)['top_score'] "
                     "(cross-encoder, 0-1 via to_prob)",
        **C.runtime_config(),
        source_csv_sha256=C.dataset_sha256(),
        split_manifest_sha256=C.sha256_file(C.SPLIT_MANIFEST_PATH),
        ground_truth_manifest_sha256=C.sha256_file(C.GROUND_TRUTH_MANIFEST_PATH)
        if C.GROUND_TRUTH_MANIFEST_PATH.exists() else None,
        negative_ground_truth_manifest_sha256=C.sha256_file(C.NEGATIVE_MANIFEST_PATH)
        if C.NEGATIVE_MANIFEST_PATH.exists() else None,
        dev_positive_file=str(DEV_POSITIVES.relative_to(ROOT).as_posix()),
        dev_negative_file=str(DEV_NEGATIVES.relative_to(ROOT).as_posix()),
        negative_annotation_status="auto_curated_unreviewed",
        elapsed_seconds=round(elapsed, 1),
        limited_to=args.limit,
    )
    C.write_json(SUMMARY_PATH, summary)

    cm = metrics["confusion_matrix"]
    print("\n" + "=" * 62)
    print(f"ABSTAIN_FLOOR = {threshold:.4f}")
    print(f"balanced accuracy {metrics['balanced_accuracy']:.4f}   "
          f"accuracy {metrics['accuracy']:.4f}   f1 {metrics['f1']:.4f}")
    print(f"precision {metrics['precision']:.4f}   recall {metrics['recall']:.4f}")
    print(f"false answer rate {metrics['false_answer_rate']:.4f}   "
          f"false refusal rate {metrics['false_refusal_rate']:.4f}")
    print(f"confusion  TP {cm['true_positive']}  FP {cm['false_positive']}  "
          f"TN {cm['true_negative']}  FN {cm['false_negative']}")
    print(f"answerable   median {summary['positive_score_stats']['median']:.4f}   "
          f"p10 {summary['positive_score_stats']['p10']:.4f}")
    print(f"out-of-scope median {summary['negative_score_stats']['median']:.4f}   "
          f"p90 {summary['negative_score_stats']['p90']:.4f}")
    for k, v in negatives_by_type.items():
        print(f"  {k:<24} refused {v['refused']}/{v['n']}  "
              f"median score {v['score']['median']:.4f}")
    print("=" * 62)
    if metrics["balanced_accuracy"] < 0.75:
        print("WARNING: the distributions overlap heavily. Check the reranker loaded and that "
              "the negatives really are out of scope before trusting the gate.")

    print(f"\nsaved: {PER_QUERY_PATH.relative_to(ROOT)}")
    print(f"saved: {SUMMARY_PATH.relative_to(ROOT)}")
    print(f"saved: {CANDIDATES_PATH.relative_to(ROOT)}")

    if args.no_apply or args.limit:
        print("\n.env not modified (--no-apply or --limit).")
        return 0

    changed, how = update_env_file(ENV_PATH, threshold)
    print(f"\n.env ABSTAIN_FLOOR: {how}" + (" (no other line touched)" if changed else ""))
    changed_example, how_example = update_env_file(ENV_EXAMPLE_PATH, threshold)
    print(f".env.example ABSTAIN_FLOOR: {how_example}")
    print("ABSTAIN_FLOOR now comes from the environment and is backed by "
          f"{SUMMARY_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
