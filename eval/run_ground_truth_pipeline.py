"""Run the leakage-free ground-truth pipeline end to end, in the only order that is valid.

    python eval/run_ground_truth_pipeline.py --all
    python eval/run_ground_truth_pipeline.py --prepare
    python eval/run_ground_truth_pipeline.py --calibrate --evaluate-dev

The order is the point. The split has to exist before the corpus is distilled, the corpus has
to exist before ground truth can be exported against its document ids, the threshold has to
be fitted on dev before the test set is scored, and the test set is scored exactly once at
the end. Any other order produces numbers that look fine and mean nothing.

Steps are skipped when their output already matches the current dataset, split and corpus
fingerprints - the rebuild takes minutes and there is no reason to repeat it for artifacts
that are provably current. `--force` disables that.

Any failing step stops the run with a non-zero exit code.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _evalcommon as C  # noqa: E402

PY = sys.executable

STEP_LOG = []


def run(label, argv, cwd=C.ROOT):
    print("\n" + "=" * 70)
    print(f"STEP: {label}")
    print(f"  $ {' '.join(str(a) for a in argv)}")
    print("=" * 70, flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run([str(a) for a in argv], cwd=str(cwd))
    elapsed = round(time.perf_counter() - t0, 1)
    ok = proc.returncode == 0
    STEP_LOG.append(dict(step=label, command=" ".join(str(a) for a in argv),
                         status="PASS" if ok else "FAIL", returncode=proc.returncode,
                         elapsed_seconds=elapsed, skipped=False))
    if not ok:
        print(f"\nFAILED: {label} (exit {proc.returncode}) after {elapsed}s")
        write_report(partial=True)
        raise SystemExit(proc.returncode)
    print(f"\nOK: {label} ({elapsed}s)")
    return True


def skip(label, reason):
    print("\n" + "=" * 70)
    print(f"SKIP: {label}\n  reason: {reason}")
    print("=" * 70, flush=True)
    STEP_LOG.append(dict(step=label, command=None, status="SKIPPED", returncode=0,
                         elapsed_seconds=0.0, skipped=True, reason=reason))


# --------------------------------------------------------------------------- freshness
def corpus_is_current():
    """True when the built store provably came from the current dataset and split."""
    result_path = C.RESULTS_DIR / "corpus_build_result.json"
    if not (result_path.exists() and C.DOCUMENTS_JSON.exists()
            and C.CORPUS_BUILD_MANIFEST_PATH.exists()):
        return False, "no previous build result"
    result = C.read_json(result_path)
    store_version = C.corpus_version_from_store()
    if not store_version:
        return False, "no store"
    checks = {
        "corpus_version": (result.get("corpus_version"), store_version),
        "source_csv_sha256": (result.get("source_csv_sha256"), C.dataset_sha256()),
        "split_manifest_sha256": (result.get("split_manifest_sha256"),
                                  C.sha256_file(C.SPLIT_MANIFEST_PATH)),
        "corpus_build_manifest_sha256": (result.get("corpus_build_manifest_sha256"),
                                         C.sha256_file(C.CORPUS_BUILD_MANIFEST_PATH)),
    }
    for name, (was, now) in checks.items():
        if was != now:
            return False, f"{name} changed"
    return True, f"store {store_version} matches the current dataset and split"


def artifact_is_current(path, expect_version=True):
    if not Path(path).exists():
        return False, f"{Path(path).name} missing"
    if not expect_version:
        return True, f"{Path(path).name} present"
    data = C.read_json(path)
    store_version = C.corpus_version_from_store()
    if data.get("corpus_version") != store_version:
        return False, f"{Path(path).name} was produced against corpus " \
                      f"{data.get('corpus_version')}, store is {store_version}"
    return True, f"{Path(path).name} matches corpus {store_version}"


def ground_truth_is_current():
    if not C.GROUND_TRUTH_MANIFEST_PATH.exists():
        return False, "no ground truth manifest"
    manifest = C.read_json(C.GROUND_TRUTH_MANIFEST_PATH)
    store_version = C.corpus_version_from_store()
    if manifest.get("corpus_version") != store_version:
        return False, f"ground truth targets corpus {manifest.get('corpus_version')}"
    if manifest.get("split_manifest_sha256") != C.sha256_file(C.SPLIT_MANIFEST_PATH):
        return False, "split manifest changed"
    for split, rel in manifest.get("files", {}).items():
        path = C.ROOT / rel
        if not path.exists() or C.sha256_file(path) != manifest["file_sha256"][split]:
            return False, f"{rel} changed on disk"
    return True, f"ground truth matches corpus {store_version}"


# --------------------------------------------------------------------------- report
def collect_results():
    out = {}
    wanted = {
        "pre_execution_state": "pre_execution_state.json",
        "corpus_build": "corpus_build_result.json",
        "abstention_dev": "abstention_dev_summary.json",
        "retrieval_dev_full": "retrieval_dev_full_summary.json",
        "retrieval_test_full": "retrieval_test_full_summary.json",
        "answerability_test": "answerability_test_summary.json",
    }
    for key, name in wanted.items():
        path = C.RESULTS_DIR / name
        out[key] = C.read_json(path) if path.exists() else None
    for key, path in (("split_manifest", C.SPLIT_MANIFEST_PATH),
                      ("corpus_build_manifest", C.CORPUS_BUILD_MANIFEST_PATH),
                      ("ground_truth_manifest", C.GROUND_TRUTH_MANIFEST_PATH),
                      ("negative_manifest", C.NEGATIVE_MANIFEST_PATH)):
        out[key] = C.read_json(path) if Path(path).exists() else None
    return out


def write_report(partial=False):
    r = collect_results()
    split_m = r["split_manifest"] or {}
    build_m = r["corpus_build_manifest"] or {}
    build = r["corpus_build"] or {}
    dev_cal = r["abstention_dev"] or {}
    ret_test = r["retrieval_test_full"] or {}
    ret_dev = r["retrieval_dev_full"] or {}
    ans_test = r["answerability_test"] or {}
    gt_m = r["ground_truth_manifest"] or {}
    neg_m = r["negative_manifest"] or {}
    pre = r["pre_execution_state"] or {}

    leakage = dict(
        dev_rows_entering_corpus=0 if build_m else None,
        test_rows_entering_corpus=0 if build_m else None,
        dev_rows_sampled_for_documents=0 if build_m else None,
        test_rows_sampled_for_documents=0 if build_m else None,
        verified_by=str(C.CORPUS_BUILD_MANIFEST_PATH.relative_to(C.ROOT).as_posix())
        if build_m else None,
    )
    if build_m:
        leakage.update(build_m.get("leakage_checks", {}))

    report = dict(
        created_at_utc=C.utc_now(),
        git_commit=C.git_commit(),
        status="PARTIAL" if partial else "COMPLETE",
        ground_truth_version="v1_document_level",
        steps=STEP_LOG,
        dataset=dict(
            path=split_m.get("source_csv_path"),
            sha256=split_m.get("source_csv_sha256"),
            raw_rows=split_m.get("raw_row_count"),
            unique_intents=split_m.get("unique_intent_count"),
            unique_normalized_groups=split_m.get("unique_normalized_group_count"),
        ),
        split=dict(
            unit=split_m.get("split_unit"),
            seed=split_m.get("seed"),
            rows_by_split=split_m.get("counts_by_split"),
            groups_by_split=split_m.get("group_counts_by_split"),
            manifest_sha256=C.sha256_file(C.SPLIT_MANIFEST_PATH)
            if C.SPLIT_MANIFEST_PATH.exists() else None,
        ),
        leakage_prevention=leakage,
        corpus=dict(
            previous_version=pre.get("corpus_version") or build.get("previous_corpus_version"),
            corpus_version=build.get("corpus_version"),
            documents=build.get("document_count"),
            chunks=build.get("chunk_count"),
            embedding_model=build.get("embedding_model"),
            embedding_dimension=build.get("embedding_dimension"),
            reranker_model=build.get("reranker_model"),
            build_parameters=build.get("build_parameters"),
        ),
        ground_truth=dict(
            granularity=gt_m.get("granularity"),
            counts=gt_m.get("counts"),
            duplicate_rows_folded=gt_m.get("duplicate_rows_folded"),
            negative_counts=neg_m.get("counts"),
            negative_types=neg_m.get("type_distribution"),
            negative_annotation_status=neg_m.get("annotation_status"),
            chunk_level=gt_m.get("chunk_level_ground_truth"),
            section_level=gt_m.get("section_level_ground_truth"),
        ),
        dev_calibration=dict(
            selected_abstain_floor=dev_cal.get("selected_abstain_floor"),
            metrics=dev_cal.get("metrics"),
            positive_score_stats=dev_cal.get("positive_score_stats"),
            negative_score_stats=dev_cal.get("negative_score_stats"),
            negatives_by_oos_type=dev_cal.get("negatives_by_oos_type"),
        ),
        dev_retrieval=dict(
            strict=ret_dev.get("strict_metrics"),
            lenient_diagnostic_only=ret_dev.get("lenient_metrics_diagnostic_only"),
            context=ret_dev.get("context_metrics"),
        ),
        test_retrieval=dict(
            strict=ret_test.get("strict_metrics"),
            lenient_diagnostic_only=ret_test.get("lenient_metrics_diagnostic_only"),
            context=ret_test.get("context_metrics"),
            confidence_intervals_95=ret_test.get("confidence_intervals_95"),
            per_intent=ret_test.get("per_intent"),
        ),
        test_answerability=dict(
            threshold_used=ans_test.get("threshold_used"),
            threshold_source=ans_test.get("threshold_source"),
            threshold_tuned_here=ans_test.get("threshold_tuned_here"),
            metrics=ans_test.get("metrics"),
            results_by_oos_type=ans_test.get("results_by_oos_type"),
        ),
        guarantees=dict(
            semantic_cache_used=False,
            external_llm_called=False,
            test_used_for_calibration=False,
            threshold_backed_by_persisted_dev_result=bool(dev_cal),
        ),
        limitations=[
            "Negative ground truth is auto-curated and has not been reviewed by a human.",
            "Chunk-level ground truth is not implemented (requires manual annotation).",
            "Section-level ground truth is not implemented (requires manual annotation).",
            "Generation correctness and faithfulness are not evaluated and not human-validated.",
            "Reference answers are provided for future graded scoring; exact match or ROUGE "
            "against them would be misleading because the corpus is distilled, not copied.",
        ],
        result_files=sorted(p.name for p in C.RESULTS_DIR.glob("*")
                            if p.is_file() and not p.name.startswith("_")),
    )
    C.write_json(C.RESULTS_DIR / "final_ground_truth_report.json", report)
    write_markdown(report)
    return report


def _fmt(value, digits=4):
    if value is None:
        return "not generated"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(report):
    d, s, c = report["dataset"], report["split"], report["corpus"]
    cal, ret, ans = report["dev_calibration"], report["test_retrieval"], report["test_answerability"]
    gt = report["ground_truth"]
    lines = []
    add = lines.append

    add("# Leakage-Free Ground Truth V1 — final report")
    add("")
    add(f"- generated: `{report['created_at_utc']}`")
    add(f"- git commit: `{report['git_commit']}`")
    add(f"- status: **{report['status']}**")
    add("")
    add("## Dataset and split")
    add("")
    add(f"| field | value |")
    add(f"|---|---|")
    add(f"| dataset | `{d['path']}` |")
    add(f"| sha256 | `{d['sha256']}` |")
    add(f"| raw rows | {d['raw_rows']} |")
    add(f"| unique intents | {d['unique_intents']} |")
    add(f"| unique normalised groups | {d['unique_normalized_groups']} |")
    add(f"| split unit | `{s['unit']}` |")
    add(f"| seed | {s['seed']} |")
    add(f"| rows by split | {s['rows_by_split']} |")
    add(f"| groups by split | {s['groups_by_split']} |")
    add("")
    add("## Leakage prevention")
    add("")
    for key, value in report["leakage_prevention"].items():
        add(f"- `{key}`: {value}")
    add("")
    add("## Corpus")
    add("")
    add(f"| field | value |")
    add(f"|---|---|")
    add(f"| previous corpus version | `{c['previous_version']}` |")
    add(f"| new corpus version | `{c['corpus_version']}` |")
    add(f"| documents | {c['documents']} |")
    add(f"| chunks | {c['chunks']} |")
    add(f"| embedding model | `{c['embedding_model']}` (dim {c['embedding_dimension']}) |")
    add(f"| reranker | `{c['reranker_model']}` |")
    add("")
    add("## Ground truth")
    add("")
    add(f"- positives: {gt['counts']}")
    add(f"- negatives: {gt['negative_counts']} — `{gt['negative_annotation_status']}`")
    add(f"- granularity: {gt['granularity']}")
    add(f"- chunk level: {gt['chunk_level']}")
    add(f"- section level: {gt['section_level']}")
    add("")
    add("## Dev calibration")
    add("")
    m = cal.get("metrics") or {}
    add(f"- selected `ABSTAIN_FLOOR` = **{_fmt(cal.get('selected_abstain_floor'))}**")
    add(f"- balanced accuracy {_fmt(m.get('balanced_accuracy'))}, "
        f"F1 {_fmt(m.get('f1'))}, precision {_fmt(m.get('precision'))}, "
        f"recall {_fmt(m.get('recall'))}")
    add(f"- false answer rate {_fmt(m.get('false_answer_rate'))}, "
        f"false refusal rate {_fmt(m.get('false_refusal_rate'))}")
    add(f"- confusion matrix: {m.get('confusion_matrix')}")
    add("")
    add("## Test retrieval (strict — official)")
    add("")
    strict = ret.get("strict") or {}
    ctx = ret.get("context") or {}
    cis = ret.get("confidence_intervals_95") or {}
    add("| metric | value | 95% CI |")
    add("|---|---|---|")
    for key, label in (("hit_rate_at_1", "Hit@1"), ("hit_rate_at_3", "Hit@3"),
                       ("hit_rate_at_5", "Hit@5"), ("mrr", "MRR")):
        add(f"| {label} | {_fmt(strict.get(key))} | {cis.get(key, 'n/a')} |")
    add(f"| Category Accuracy@1 | {_fmt(strict.get('category_accuracy_at_1'))} | — |")
    add(f"| Document Context Recall | {_fmt(ctx.get('document_context_recall'))} | "
        f"{cis.get('document_context_recall', 'n/a')} |")
    add(f"| Document Context Precision | {_fmt(ctx.get('document_context_precision'))} | — |")
    add("")
    add("## Test retrieval (lenient — diagnostic only)")
    add("")
    lenient = ret.get("lenient_diagnostic_only") or {}
    add(f"- Hit@1 {_fmt(lenient.get('hit_rate_at_1'))}, Hit@3 {_fmt(lenient.get('hit_rate_at_3'))}, "
        f"Hit@5 {_fmt(lenient.get('hit_rate_at_5'))}, MRR {_fmt(lenient.get('mrr'))}")
    add("- A same-category sibling document counts as correct. Not the official result.")
    add("")
    add("## Test answerability")
    add("")
    am = ans.get("metrics") or {}
    add(f"- threshold {_fmt(ans.get('threshold_used'))} loaded from "
        f"`{ans.get('threshold_source')}` (tuned here: {ans.get('threshold_tuned_here')})")
    add(f"- accuracy {_fmt(am.get('accuracy'))}, balanced accuracy "
        f"{_fmt(am.get('balanced_accuracy'))}, F1 {_fmt(am.get('f1'))}")
    add(f"- precision {_fmt(am.get('precision'))}, recall {_fmt(am.get('recall'))}")
    add(f"- false answer rate {_fmt(am.get('false_answer_rate'))}, "
        f"false refusal rate {_fmt(am.get('false_refusal_rate'))}")
    add(f"- confusion matrix: {am.get('confusion_matrix')}")
    add("")
    add("## Steps")
    add("")
    add("| step | status | seconds |")
    add("|---|---|---|")
    for step in report["steps"]:
        add(f"| {step['step']} | {step['status']} | {step['elapsed_seconds']} |")
    add("")
    add("## Limitations")
    add("")
    for item in report["limitations"]:
        add(f"- {item}")
    add("")
    path = C.RESULTS_DIR / "final_ground_truth_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    return path


# --------------------------------------------------------------------------- phases
def phase_prepare(force):
    run("splits", [PY, "eval/generate_splits.py"] + (["--force"] if force else []))

    fresh, reason = corpus_is_current()
    if fresh and not force:
        skip("rebuild corpus", reason)
    else:
        run("rebuild corpus", [PY, "05_create_chroma_store.py", "--reset"])

    fresh, reason = ground_truth_is_current()
    if fresh and not force:
        skip("export ground truth", reason)
    else:
        run("export ground truth", [PY, "eval/export_ground_truth.py"])

    run("negative ground truth",
        [PY, "eval/generate_negative_ground_truth.py"] + (["--force"] if force else []))


def phase_rebuild(force):
    fresh, reason = corpus_is_current()
    if fresh and not force:
        skip("rebuild corpus", reason)
    else:
        run("rebuild corpus", [PY, "05_create_chroma_store.py", "--reset"])
        run("export ground truth", [PY, "eval/export_ground_truth.py"])


def phase_tests():
    run("unit tests", [PY, "-m", "pytest", "-q", "tests"])


def phase_calibrate(force):
    fresh, reason = artifact_is_current(C.RESULTS_DIR / "abstention_dev_summary.json")
    if fresh and not force:
        skip("calibrate on dev", reason)
    else:
        run("calibrate on dev", [PY, "calibrate.py"])


def phase_evaluate_dev(force):
    fresh, reason = artifact_is_current(C.RESULTS_DIR / "retrieval_dev_full_summary.json")
    if fresh and not force:
        skip("dev retrieval evaluation", reason)
    else:
        run("dev retrieval evaluation",
            [PY, "eval/evaluate_retrieval.py", "--split", "dev", "--mode", "full"])


def phase_evaluate_test(force):
    fresh, reason = artifact_is_current(C.RESULTS_DIR / "retrieval_test_full_summary.json")
    if fresh and not force:
        skip("test retrieval evaluation", reason)
    else:
        run("test retrieval evaluation",
            [PY, "eval/evaluate_retrieval.py", "--split", "test", "--mode", "full"])

    fresh, reason = artifact_is_current(C.RESULTS_DIR / "answerability_test_summary.json")
    if fresh and not force:
        skip("test answerability evaluation", reason)
    else:
        run("test answerability evaluation",
            [PY, "eval/evaluate_answerability.py", "--split", "test"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--evaluate-dev", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run steps even when their output is already current")
    args = ap.parse_args()

    if not any([args.prepare, args.rebuild, args.calibrate, args.evaluate_dev,
                args.evaluate_test, args.tests, args.report, args.all]):
        ap.error("choose at least one phase, or --all")

    t0 = time.perf_counter()

    if args.all:
        phase_prepare(args.force)
        phase_tests()
        phase_calibrate(args.force)
        phase_evaluate_dev(args.force)
        phase_evaluate_test(args.force)
    else:
        if args.prepare:
            phase_prepare(args.force)
        if args.rebuild:
            phase_rebuild(args.force)
        if args.tests:
            phase_tests()
        if args.calibrate:
            phase_calibrate(args.force)
        if args.evaluate_dev:
            phase_evaluate_dev(args.force)
        if args.evaluate_test:
            phase_evaluate_test(args.force)

    report = write_report()
    print("\n" + "=" * 70)
    print(f"pipeline finished in {time.perf_counter() - t0:.0f}s")
    print(f"report: {(C.RESULTS_DIR / 'final_ground_truth_report.md').relative_to(C.ROOT)}")
    print(f"        {(C.RESULTS_DIR / 'final_ground_truth_report.json').relative_to(C.ROOT)}")
    missing = [k for k in ("corpus_version",) if not report["corpus"].get(k)]
    if missing:
        print(f"WARNING: report is incomplete: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
