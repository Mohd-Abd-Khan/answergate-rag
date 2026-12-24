"""Export document-level retrieval ground truth for the dev and test splits.

    python eval/export_ground_truth.py

One evaluation query per split *group*, not per raw row. The CSV repeats normalised
questions, and scoring the same question three times would silently weight whichever
phrasings happen to be duplicated - the duplicates are recorded on the record instead
(`group_source_row_ids`, `duplicate_row_count`) so nothing is lost.

The canonical row of a group is its lowest `source_row_id`: deterministic, and stable as
long as the CSV is not reordered.

`expected_document_id` is derived from the rebuilt documents.json every time. It is never
hard-coded: document ids are alphabetical ranks of the intent, so adding one intent shifts
every id after it, and a stale hard-coded label would quietly score the wrong document.

V1 is document-level only. `relevant_chunk_ids` and `relevant_sections` stay empty and are
marked unannotated - deriving them from response text overlap would produce labels that
look real and are not.
"""
import argparse
import collections
import sqlite3
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _evalcommon as C  # noqa: E402

import pandas as pd  # noqa: E402

docs_mod = import_module("01_documents")

DEV_PATH = C.EVAL_DIR / "retrieval_ground_truth_dev.jsonl"
TEST_PATH = C.EVAL_DIR / "retrieval_ground_truth_test.jsonl"

FIELD_ORDER = [
    "query_id", "source_row_id", "group_source_row_ids", "duplicate_row_count",
    "split_group_id", "question", "normalized_question", "expected_intent",
    "expected_document_id", "expected_category", "sibling_document_ids",
    "reference_answer", "reference_answer_clean", "answerable", "split", "flags",
    "annotation_status", "relevant_chunk_ids", "relevant_sections",
    "corpus_version", "source_csv_sha256", "split_manifest_sha256",
]


def clean_reference_answer(text):
    """Readable form of the paired response, using the pipeline's own cleaning rules.

    Placeholders become plain words (02_preprocessing.surface), the empathy boilerplate the
    corpus builder strips is stripped here too (01_documents.BOILER), whitespace collapses.
    Nothing is added, nothing is rewritten, and no model is involved - this is a reference
    answer, not a generated one.
    """
    import re

    # A handful of responses nest placeholders - {{{{Account Type}} Profile}} - and one pass
    # of surface() only resolves the inner pair, leaving braces in a reference answer that is
    # meant to be human-readable. Re-apply until it stops changing.
    surfaced = C.surface(text)
    for _ in range(5):
        again = C.surface(surfaced)
        if again == surfaced:
            break
        surfaced = again

    parts = re.split(r"(?<=[.!?])\s+|\n+|(?<=:)\s+(?=\d[\.\)])", surfaced)
    kept = [p.strip() for p in parts if p.strip() and not docs_mod.BOILER.search(p)]
    cleaned = re.sub(r"\s+", " ", " ".join(kept)).strip()
    # An answer that is boilerplate end to end must not become an empty reference.
    return cleaned or surfaced


def store_document_ids(db_path=None):
    """Document ids actually present in the built store, read without loading a model."""
    db = Path(db_path) if db_path else C.ROOT / "chroma_db" / "chroma.sqlite3"
    if not db.exists():
        raise SystemExit(f"No Chroma store at {db}. Run: python 05_create_chroma_store.py --reset")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "select distinct m.string_value from embedding_metadata m "
            "where m.key = 'document_id' and m.string_value is not null").fetchall()
    finally:
        con.close()
    return {r[0] for r in rows}


def build_records(split, split_rows, raw_df, intent_doc, cat_docs, corpus_version,
                  csv_sha, manifest_sha):
    groups = collections.defaultdict(list)
    for row in split_rows:
        if row["split"] == split:
            groups[row["split_group_id"]].append(row)

    records = []
    # Order by (intent, canonical row id) so query_id assignment is deterministic.
    ordered = sorted(groups.items(),
                     key=lambda kv: (kv[1][0]["intent"],
                                     min(r["source_row_id"] for r in kv[1])))
    for i, (gid, rows) in enumerate(ordered, start=1):
        rows = sorted(rows, key=lambda r: r["source_row_id"])
        canonical = rows[0]
        intent = canonical["intent"]
        if intent not in intent_doc:
            raise SystemExit(f"Intent {intent!r} has no document in the rebuilt corpus.")
        did = intent_doc[intent]
        category = canonical["category"]
        raw = raw_df.loc[canonical["source_row_id"]]

        records.append({
            "query_id": f"{split}_q_{i:06d}",
            "source_row_id": canonical["source_row_id"],
            "group_source_row_ids": [r["source_row_id"] for r in rows],
            "duplicate_row_count": len(rows),
            "split_group_id": gid,
            "question": canonical["question"],
            "normalized_question": canonical["normalized_question"],
            "expected_intent": intent,
            "expected_document_id": did,
            "expected_category": category,
            "sibling_document_ids": [d for d in cat_docs.get(category, []) if d != did],
            "reference_answer": str(raw["response"]),
            "reference_answer_clean": clean_reference_answer(raw["response"]),
            "answerable": True,
            "split": split,
            "flags": str(raw.get("flags", "")),
            "annotation_status": "auto_document_level",
            "relevant_chunk_ids": [],
            "relevant_sections": [],
            "corpus_version": corpus_version,
            "source_csv_sha256": csv_sha,
            "split_manifest_sha256": manifest_sha,
        })
    return [{k: r[k] for k in FIELD_ORDER} for r in records]


def assert_ground_truth_is_sound(records, split, expected_per_intent, expected_total,
                                 corpus_row_ids, store_docs, corpus_version):
    errors = []

    if len(records) != expected_total:
        errors.append(f"{split}: {len(records)} queries, expected {expected_total}")

    qids = [r["query_id"] for r in records]
    if len(set(qids)) != len(qids):
        errors.append(f"{split}: duplicate query_id")

    keys = [(r["split"], r["expected_intent"], r["normalized_question"]) for r in records]
    if len(set(keys)) != len(keys):
        errors.append(f"{split}: duplicate (split, expected_intent, normalized_question)")

    per_intent = collections.Counter(r["expected_intent"] for r in records)
    for intent, n in sorted(per_intent.items()):
        if n != expected_per_intent:
            errors.append(f"{split}/{intent}: {n} queries, expected {expected_per_intent}")

    for r in records:
        if r["split"] != split:
            errors.append(f"{r['query_id']}: split label is {r['split']!r}")
        if r["expected_document_id"] not in store_docs:
            errors.append(f"{r['query_id']}: document {r['expected_document_id']} not in store")
        if r["corpus_version"] != corpus_version:
            errors.append(f"{r['query_id']}: stale corpus_version")
        if r["relevant_chunk_ids"] or r["relevant_sections"]:
            errors.append(f"{r['query_id']}: V1 must not carry chunk/section labels")
        if r["answerable"] is not True:
            errors.append(f"{r['query_id']}: answerable must be True")
        if r["expected_document_id"] in r["sibling_document_ids"]:
            errors.append(f"{r['query_id']}: expected document listed as its own sibling")
        leaked = set(r["group_source_row_ids"]) & corpus_row_ids
        if leaked:
            errors.append(f"{r['query_id']}: {len(leaked)} group row(s) are corpus rows")
        if r["source_row_id"] not in r["group_source_row_ids"]:
            errors.append(f"{r['query_id']}: canonical row missing from its own group")
        if not str(r["reference_answer_clean"]).strip():
            errors.append(f"{r['query_id']}: empty reference_answer_clean")

    if errors:
        raise SystemExit(f"GROUND TRUTH VALIDATION FAILED ({split}):\n  - "
                         + "\n  - ".join(errors[:40])
                         + (f"\n  ... and {len(errors) - 40} more" if len(errors) > 40 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    manifest = C.load_split_manifest()
    csv_path = C.find_csv()
    csv_sha = C.verify_dataset_matches_manifest(manifest, csv_path)
    manifest_sha = C.sha256_file(C.SPLIT_MANIFEST_PATH)

    split_rows = C.load_splits()
    raw_df = pd.read_csv(csv_path)
    if len(raw_df) != manifest["raw_row_count"]:
        raise SystemExit("CSV row count no longer matches the split manifest.")

    documents = C.load_documents()
    intent_doc = C.intent_to_document(documents)
    cat_docs = C.category_to_documents(documents)
    corpus_version = C.corpus_version_from_store()
    if not corpus_version:
        raise SystemExit("The store has no corpus version. Rebuild before exporting.")

    build_result_path = C.RESULTS_DIR / "corpus_build_result.json"
    if build_result_path.exists():
        built = C.read_json(build_result_path)
        if built.get("corpus_version") != corpus_version:
            raise SystemExit(
                f"documents.json / store fingerprint ({corpus_version}) does not match "
                f"corpus_build_result.json ({built.get('corpus_version')}). Rebuild first.")

    store_docs = store_document_ids()
    missing = set(intent_doc.values()) - store_docs
    if missing:
        raise SystemExit(f"documents.json references document ids absent from the store: "
                         f"{sorted(missing)}")

    corpus_row_ids = {r["source_row_id"] for r in split_rows if r["split"] == "corpus"}

    written = {}
    for split, path, per_intent in (("dev", DEV_PATH, C.DEV_GROUPS_PER_INTENT),
                                    ("test", TEST_PATH, C.TEST_GROUPS_PER_INTENT)):
        records = build_records(split, split_rows, raw_df, intent_doc, cat_docs,
                                corpus_version, csv_sha, manifest_sha)
        expected_total = per_intent * len(intent_doc)
        assert_ground_truth_is_sound(records, split, per_intent, expected_total,
                                     corpus_row_ids, store_docs, corpus_version)
        C.write_jsonl(path, records)
        written[split] = records
        print(f"{split:<5} {len(records):>4} queries -> {path.relative_to(C.ROOT)}")

    gt_manifest = dict(
        schema_version=C.SCHEMA_VERSION,
        created_at_utc=C.utc_now(),
        git_commit=C.git_commit(),
        granularity="document_level",
        annotation_status="auto_document_level",
        evaluation_unit="unique (intent, normalised question) group; canonical row = lowest "
                        "source_row_id",
        chunk_level_ground_truth="not implemented in V1 - requires manual annotation",
        section_level_ground_truth="not implemented in V1 - requires manual annotation",
        source_csv_path=str(Path(csv_path).relative_to(C.ROOT).as_posix()),
        source_csv_sha256=csv_sha,
        split_manifest_sha256=manifest_sha,
        corpus_version=corpus_version,
        document_count=len(documents),
        intent_to_document_id=intent_doc,
        category_to_document_ids=cat_docs,
        counts={split: len(recs) for split, recs in written.items()},
        counts_by_intent={
            split: dict(sorted(collections.Counter(
                r["expected_intent"] for r in recs).items()))
            for split, recs in written.items()},
        duplicate_rows_folded={
            split: int(sum(r["duplicate_row_count"] for r in recs) - len(recs))
            for split, recs in written.items()},
        files={"dev": str(DEV_PATH.relative_to(C.ROOT).as_posix()),
               "test": str(TEST_PATH.relative_to(C.ROOT).as_posix())},
        file_sha256={"dev": C.sha256_file(DEV_PATH), "test": C.sha256_file(TEST_PATH)},
    )
    C.write_json(C.GROUND_TRUTH_MANIFEST_PATH, gt_manifest)
    print(f"manifest -> {C.GROUND_TRUTH_MANIFEST_PATH.relative_to(C.ROOT)}")
    print(f"corpus version stamped on every record: {corpus_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
