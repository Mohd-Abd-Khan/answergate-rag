"""Deterministic corpus/dev/test split, written before anything is indexed.

    python eval/generate_splits.py            # validate the existing split
    python eval/generate_splits.py --force    # regenerate it

The atomic unit is the *group* (intent, normalise(instruction)), not the row. The raw CSV
repeats 2,799 normalised questions, so a row-level split would put the same question in the
corpus and in the test set and every retrieval number after that would be meaningless.
Whole groups move together, so a held-out question - and every duplicate of it - is absent
from the knowledge base entirely.

Per intent: 20 groups to dev, 30 to test, everything else to corpus. Stratification is per
intent because intent is the retrieval label; category follows from it (each intent has
exactly one category in this dataset).

Determinism: one RNG stream per intent, seeded with f"{SEED}:{intent}". That makes each
intent's draw independent of the others, so adding or removing an intent cannot re-roll the
rest of the split.
"""
import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _evalcommon as C  # noqa: E402

import pandas as pd  # noqa: E402


def build_rows(csv_path):
    """One record per raw CSV row, carrying its group key and stable identity."""
    df = pd.read_csv(csv_path)
    required = ["instruction", "response", "intent", "category"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing required column(s): {missing}")

    rows = []
    for source_row_id, rec in enumerate(df.itertuples(index=False)):
        instruction = str(getattr(rec, "instruction"))
        response = str(getattr(rec, "response"))
        intent = str(getattr(rec, "intent"))
        category = str(getattr(rec, "category")).lower()
        rows.append(dict(
            source_row_id=source_row_id,
            row_uid=C.row_uid(source_row_id, instruction, response, intent, category),
            intent=intent,
            category=category,
            question=C.surface(instruction),
            normalized_question=C.normalise(instruction),
            split_group_id=C.group_id(intent, instruction),
            flags=str(getattr(rec, "flags", "")),
        ))
    return df, rows


def assign_splits(rows, seed=C.SEED):
    """Group -> split. One independent RNG stream per intent."""
    groups_by_intent = collections.defaultdict(set)
    for r in rows:
        groups_by_intent[r["intent"]].add(r["split_group_id"])

    assignment, per_intent = {}, {}
    for intent in sorted(groups_by_intent):
        group_ids = sorted(groups_by_intent[intent])
        needed = C.DEV_GROUPS_PER_INTENT + C.TEST_GROUPS_PER_INTENT
        if len(group_ids) <= needed:
            raise SystemExit(
                f"Intent {intent!r} has only {len(group_ids)} unique normalised questions; "
                f"{needed} would be held out, leaving nothing for the corpus. "
                f"Lower DEV_GROUPS_PER_INTENT/TEST_GROUPS_PER_INTENT in eval/_evalcommon.py.")

        rng = random.Random(f"{seed}:{intent}")
        drawn = rng.sample(group_ids, needed)
        dev = set(drawn[:C.DEV_GROUPS_PER_INTENT])
        test = set(drawn[C.DEV_GROUPS_PER_INTENT:])
        for gid in group_ids:
            assignment[gid] = "dev" if gid in dev else "test" if gid in test else "corpus"
        per_intent[intent] = dict(total_groups=len(group_ids), dev_groups=len(dev),
                                  test_groups=len(test),
                                  corpus_groups=len(group_ids) - len(dev) - len(test))
    return assignment, per_intent


def detect_cross_intent_questions(rows):
    """A normalised question under two intents makes its label ambiguous. Report, never hide."""
    by_question = collections.defaultdict(set)
    for r in rows:
        by_question[r["normalized_question"]].add(r["intent"])
    return {q: sorted(v) for q, v in by_question.items() if len(v) > 1}


def assert_split_is_sound(rows, expected_row_count, expected_intents):
    """Every check that must hold before a single document is built."""
    errors = []

    if len(rows) != expected_row_count:
        errors.append(f"row count {len(rows)} != expected {expected_row_count}")

    ids = [r["source_row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("duplicate source_row_id")
    if sorted(ids) != list(range(len(rows))):
        errors.append("source_row_id is not a dense 0..n-1 range")

    uids = [r["row_uid"] for r in rows]
    if len(set(uids)) != len(uids):
        dupes = [k for k, v in collections.Counter(uids).items() if v > 1]
        errors.append(f"{len(dupes)} duplicate row_uid value(s)")

    bad_split = {r["split"] for r in rows} - set(C.VALID_SPLITS)
    if bad_split:
        errors.append(f"invalid split label(s): {sorted(bad_split)}")

    group_splits = collections.defaultdict(set)
    for r in rows:
        group_splits[r["split_group_id"]].add(r["split"])
    crossing = {g: sorted(s) for g, s in group_splits.items() if len(s) > 1}
    if crossing:
        errors.append(f"{len(crossing)} group(s) cross splits, e.g. {list(crossing)[:3]}")

    key_splits = collections.defaultdict(set)
    for r in rows:
        key_splits[(r["intent"], r["normalized_question"])].add(r["split"])
    crossing_keys = {k for k, s in key_splits.items() if len(s) > 1}
    if crossing_keys:
        errors.append(f"{len(crossing_keys)} (intent, normalized_question) key(s) cross splits")

    by_intent = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        by_intent[r["intent"]][r["split"]].add(r["split_group_id"])

    if set(by_intent) != set(expected_intents):
        errors.append("intent set changed between CSV and split rows")

    for intent in sorted(by_intent):
        counts = {s: len(by_intent[intent][s]) for s in C.VALID_SPLITS}
        if counts["dev"] != C.DEV_GROUPS_PER_INTENT:
            errors.append(f"{intent}: {counts['dev']} dev groups, expected {C.DEV_GROUPS_PER_INTENT}")
        if counts["test"] != C.TEST_GROUPS_PER_INTENT:
            errors.append(f"{intent}: {counts['test']} test groups, expected {C.TEST_GROUPS_PER_INTENT}")
        if counts["corpus"] == 0:
            errors.append(f"{intent}: corpus is empty")
        for s in C.VALID_SPLITS:
            if counts[s] == 0:
                errors.append(f"{intent}: split {s!r} is empty")

    if errors:
        raise SystemExit("SPLIT VALIDATION FAILED:\n  - " + "\n  - ".join(errors))


def summarise(rows):
    counts_by_split = collections.Counter(r["split"] for r in rows)
    groups_by_split = collections.defaultdict(set)
    per_intent = collections.defaultdict(lambda: collections.defaultdict(
        lambda: dict(rows=0, groups=set())))
    for r in rows:
        groups_by_split[r["split"]].add(r["split_group_id"])
        cell = per_intent[r["intent"]][r["split"]]
        cell["rows"] += 1
        cell["groups"].add(r["split_group_id"])

    counts_by_intent_and_split = {
        intent: {split: dict(rows=cell["rows"], groups=len(cell["groups"]))
                 for split, cell in sorted(splits.items())}
        for intent, splits in sorted(per_intent.items())
    }
    return (dict(sorted(counts_by_split.items())),
            {k: len(v) for k, v in sorted(groups_by_split.items())},
            counts_by_intent_and_split)


def generate(csv_path, seed=C.SEED):
    df, rows = build_rows(csv_path)
    cross = detect_cross_intent_questions(rows)
    assignment, _ = assign_splits(rows, seed=seed)
    for r in rows:
        r["split"] = assignment[r["split_group_id"]]

    expected_intents = sorted(df.intent.astype(str).unique())
    assert_split_is_sound(rows, len(df), expected_intents)

    counts_by_split, group_counts_by_split, counts_by_intent_and_split = summarise(rows)
    manifest = dict(
        schema_version=C.SCHEMA_VERSION,
        created_at_utc=C.utc_now(),
        seed=seed,
        split_unit="(intent, normalise(instruction))",
        dev_groups_per_intent=C.DEV_GROUPS_PER_INTENT,
        test_groups_per_intent=C.TEST_GROUPS_PER_INTENT,
        source_csv_path=str(Path(csv_path).relative_to(C.ROOT).as_posix()),
        source_csv_sha256=C.sha256_file(csv_path),
        raw_row_count=len(rows),
        unique_intent_count=len(expected_intents),
        unique_normalized_group_count=len({r["split_group_id"] for r in rows}),
        counts_by_split=counts_by_split,
        group_counts_by_split=group_counts_by_split,
        counts_by_intent_and_split=counts_by_intent_and_split,
        cross_intent_normalized_questions=len(cross),
        cross_intent_examples={q: v for q, v in list(cross.items())[:10]},
        generator_file_sha256=C.sha256_file(__file__),
        git_commit_before_execution=C.git_commit(),
    )
    return rows, manifest, cross


ORDERED_FIELDS = ["source_row_id", "row_uid", "intent", "category", "question",
                  "normalized_question", "split_group_id", "split", "flags"]


def to_output_rows(rows):
    return [{k: r[k] for k in ORDERED_FIELDS} for r in rows]


def validate_existing(csv_path):
    """Re-derive the split and confirm the files on disk match it byte for byte."""
    if not C.SPLITS_PATH.exists() or not C.SPLIT_MANIFEST_PATH.exists():
        raise SystemExit("No split artifacts found. Run with --force to create them.")

    existing_rows = C.read_jsonl(C.SPLITS_PATH)
    existing_manifest = C.read_json(C.SPLIT_MANIFEST_PATH)
    C.verify_dataset_matches_manifest(existing_manifest, csv_path)

    rows, manifest, _ = generate(csv_path, seed=existing_manifest.get("seed", C.SEED))
    fresh = to_output_rows(rows)

    if C.canonical_json(fresh) != C.canonical_json(existing_rows):
        raise SystemExit(
            "eval/splits.jsonl does not match a fresh deterministic regeneration.\n"
            "The file was edited by hand or the dataset changed. Rerun with --force.")

    for field in ("counts_by_split", "group_counts_by_split", "counts_by_intent_and_split",
                  "raw_row_count", "unique_normalized_group_count", "source_csv_sha256"):
        if existing_manifest.get(field) != manifest.get(field):
            raise SystemExit(f"split_manifest.json field {field!r} is stale. Rerun with --force.")

    assert_split_is_sound(existing_rows, existing_manifest["raw_row_count"],
                          sorted({r["intent"] for r in existing_rows}))
    return existing_rows, existing_manifest


def report(rows, manifest):
    print(f"rows            : {manifest['raw_row_count']:,}")
    print(f"intents         : {manifest['unique_intent_count']}")
    print(f"groups          : {manifest['unique_normalized_group_count']:,}")
    print(f"rows by split   : {manifest['counts_by_split']}")
    print(f"groups by split : {manifest['group_counts_by_split']}")
    print(f"cross-intent normalised questions: {manifest['cross_intent_normalized_questions']}")
    smallest = min(manifest["counts_by_intent_and_split"].items(),
                   key=lambda kv: kv[1]["corpus"]["groups"])
    print(f"smallest corpus intent: {smallest[0]} "
          f"({smallest[1]['corpus']['groups']} groups / {smallest[1]['corpus']['rows']} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true",
                    help="regenerate the split files instead of validating them")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    csv_path = C.find_csv()
    print(f"dataset: {csv_path}")

    if not args.force:
        rows, manifest = validate_existing(csv_path)
        print("existing split validated: deterministic regeneration matches on disk\n")
        report(rows, manifest)
        return 0

    rows, manifest, cross = generate(csv_path, seed=args.seed)
    if cross:
        print(f"NOTE: {len(cross)} normalised question(s) appear under more than one intent; "
              f"each is kept with its own intent and forms a separate group.")
    C.write_jsonl(C.SPLITS_PATH, to_output_rows(rows))
    C.write_json(C.SPLIT_MANIFEST_PATH, manifest)
    print(f"wrote {C.SPLITS_PATH.relative_to(C.ROOT)} and "
          f"{C.SPLIT_MANIFEST_PATH.relative_to(C.ROOT)}\n")
    report(rows, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
