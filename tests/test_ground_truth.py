"""The exported ground truth: counts, mapping, and the guarantee that no scored question
was also used to build the knowledge base."""
import collections
import sqlite3
from pathlib import Path

import pytest


def store_document_ids():
    db = Path(__file__).resolve().parent.parent / "chroma_db" / "chroma.sqlite3"
    if not db.exists():
        pytest.skip("no Chroma store - run: python 05_create_chroma_store.py --reset")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute("select distinct string_value from embedding_metadata "
                           "where key = 'document_id' and string_value is not null").fetchall()
    finally:
        con.close()
    return {r[0] for r in rows}


def test_ground_truth_mapping_is_one_to_one(common, documents, ground_truth):
    mapping = common.intent_to_document(documents)
    assert len(mapping) == len(set(mapping.values())), "two intents share a document id"
    assert len(mapping) == len(documents)

    for split, records in ground_truth.items():
        for rec in records:
            assert mapping[rec["expected_intent"]] == rec["expected_document_id"], (
                f"{rec['query_id']}: label disagrees with documents.json")


def test_expected_documents_exist(ground_truth):
    present = store_document_ids()
    for split, records in ground_truth.items():
        expected = {r["expected_document_id"] for r in records}
        missing = expected - present
        assert not missing, f"{split}: document(s) {sorted(missing)} are not in the store"


def test_ground_truth_counts(common, ground_truth):
    assert len(ground_truth["dev"]) == 540
    assert len(ground_truth["test"]) == 810

    for split, per_intent in (("dev", common.DEV_GROUPS_PER_INTENT),
                              ("test", common.TEST_GROUPS_PER_INTENT)):
        counts = collections.Counter(r["expected_intent"] for r in ground_truth[split])
        assert len(counts) == 27, f"{split} covers {len(counts)} intents, expected 27"
        for intent, n in sorted(counts.items()):
            assert n == per_intent, f"{split}/{intent}: {n} queries, expected {per_intent}"


def test_ground_truth_queries_not_in_corpus(split_rows, ground_truth):
    """Neither the canonical row nor any duplicate of it may be a corpus row."""
    corpus = {r["source_row_id"] for r in split_rows if r["split"] == "corpus"}
    for split, records in ground_truth.items():
        for rec in records:
            assert rec["source_row_id"] not in corpus, f"{rec['query_id']} canonical row is corpus"
            leaked = set(rec["group_source_row_ids"]) & corpus
            assert not leaked, f"{rec['query_id']}: {len(leaked)} duplicate row(s) are corpus rows"


def test_ground_truth_ids_and_keys_are_unique(ground_truth):
    for split, records in ground_truth.items():
        qids = [r["query_id"] for r in records]
        assert len(set(qids)) == len(qids)
        keys = [(r["split"], r["expected_intent"], r["normalized_question"]) for r in records]
        assert len(set(keys)) == len(keys)


def test_v1_has_no_chunk_or_section_labels(ground_truth):
    """V1 is document level. Empty lists here are a deliberate, documented limitation."""
    for split, records in ground_truth.items():
        for rec in records:
            assert rec["relevant_chunk_ids"] == []
            assert rec["relevant_sections"] == []
            assert rec["annotation_status"] == "auto_document_level"


def test_reference_answers_are_present_and_cleaned(ground_truth):
    for split, records in ground_truth.items():
        for rec in records:
            assert rec["reference_answer"].strip()
            assert rec["reference_answer_clean"].strip()
            assert "{{" not in rec["reference_answer_clean"], (
                f"{rec['query_id']}: placeholder survived cleaning")


def test_siblings_never_include_the_gold_document(ground_truth):
    for split, records in ground_truth.items():
        for rec in records:
            assert rec["expected_document_id"] not in rec["sibling_document_ids"]


def test_ground_truth_carries_current_corpus_version(common, ground_truth):
    version = common.corpus_version_from_store()
    if not version:
        pytest.skip("no store")
    for split, records in ground_truth.items():
        assert {r["corpus_version"] for r in records} == {version}
