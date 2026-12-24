"""The leakage guards in 01_documents.py.

The exclusion test runs the real build_documents() against a stub embedder, so the code path
that forms the response pool is exercised without downloading a model or spending minutes on
inference. The manifest tests check what the actual build produced.
"""
from importlib import import_module

import numpy as np
import pytest

docs_mod = import_module("01_documents")


class StubEmbedder:
    """Deterministic unit vectors. distil() only needs encode() and a dot product."""

    def encode(self, texts, **kwargs):
        rs = np.random.default_rng(13)
        vecs = rs.normal(size=(len(texts), 16))
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def stub_build(tmp_path_factory):
    """A real (small) build: same code path, tiny sample, manifest written to a temp file."""
    manifest_path = tmp_path_factory.mktemp("build") / "corpus_build_manifest.json"
    documents = docs_mod.build_documents(
        StubEmbedder(), sample=5, max_sentences=5, verbose=False,
        build_manifest_path=manifest_path)
    import json

    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    return documents, manifest


def test_corpus_builder_excludes_dev_and_test(common, split_rows, stub_build):
    """No dev or test row may reach the corpus input frame."""
    _, manifest = stub_build
    included = set(manifest["included_source_row_ids"])
    dev = {r["source_row_id"] for r in split_rows if r["split"] == "dev"}
    test = {r["source_row_id"] for r in split_rows if r["split"] == "test"}
    corpus = {r["source_row_id"] for r in split_rows if r["split"] == "corpus"}

    assert included & dev == set(), f"{len(included & dev)} dev rows entered the corpus input"
    assert included & test == set(), f"{len(included & test)} test rows entered the corpus input"
    assert included == corpus
    assert manifest["excluded_dev_source_row_count"] == len(dev)
    assert manifest["excluded_test_source_row_count"] == len(test)


def test_sampled_build_rows_are_corpus_only(split_rows, stub_build):
    """The rows that actually fed distillation must all be corpus rows."""
    _, manifest = stub_build
    corpus = {r["source_row_id"] for r in split_rows if r["split"] == "corpus"}
    held_out = {r["source_row_id"] for r in split_rows if r["split"] in ("dev", "test")}

    sampled = {rid for ids in manifest["sampled_source_row_ids_by_intent"].values()
               for rid in ids}
    assert sampled, "nothing was sampled"
    assert sampled <= corpus, f"{len(sampled - corpus)} sampled row(s) are not corpus rows"
    assert sampled & held_out == set()


def test_build_documents_records_provenance(stub_build):
    documents, _ = stub_build
    assert documents, "no documents built"
    for doc in documents:
        assert doc["build_split"] == "corpus"
        assert doc["corpus_source_row_count"] > 0
        assert doc["corpus_group_count"] > 0
        assert doc["document_id"] == doc["parent_document_id"]


def test_corpus_builder_refuses_without_a_split_file(tmp_path):
    """A missing split must raise, never silently fall back to the full CSV."""
    with pytest.raises(SystemExit) as excinfo:
        docs_mod.load_split_assignment(split_path=tmp_path / "nope.jsonl",
                                       manifest_path=tmp_path / "nope.json")
    assert "split" in str(excinfo.value).lower()


def test_corpus_builder_rejects_a_foreign_split_manifest(tmp_path, common):
    """A split generated from a different dataset must abort the build."""
    import json

    manifest = dict(common.read_json(common.SPLIT_MANIFEST_PATH))
    manifest["source_csv_sha256"] = "0" * 64
    foreign = tmp_path / "split_manifest.json"
    foreign.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        docs_mod.load_split_assignment(split_path=common.SPLITS_PATH, manifest_path=foreign)
    assert "does not match" in str(excinfo.value)


def test_real_build_manifest_has_zero_leakage(corpus_build_manifest, split_rows):
    """The manifest the shipped build actually wrote."""
    dev = {r["source_row_id"] for r in split_rows if r["split"] == "dev"}
    test = {r["source_row_id"] for r in split_rows if r["split"] == "test"}
    included = set(corpus_build_manifest["included_source_row_ids"])
    sampled = {rid for ids in corpus_build_manifest["sampled_source_row_ids_by_intent"].values()
               for rid in ids}

    assert included & dev == set()
    assert included & test == set()
    assert sampled & dev == set()
    assert sampled & test == set()
    assert corpus_build_manifest["build_split"] == "corpus"
    assert corpus_build_manifest["leakage_checks"] == dict(
        dev_rows_in_corpus_input=0, test_rows_in_corpus_input=0,
        dev_rows_sampled=0, test_rows_sampled=0)


def test_corpus_version_tracks_metadata_and_model(monkeypatch):
    """Fix 8: Changing chunk metadata or EMBED_MODEL must invalidate the corpus version."""
    store = import_module("05_create_chroma_store")
    base_chunk = {
        "chunk_id": "d0_overview_0",
        "document_id": "0",
        "parent_document_id": "0",
        "intent": "cancel_order",
        "title": "Cancel Order",
        "category": "ORDER",
        "section": "Overview",
        "effective_date": "2026-01-01",
        "is_current": "True",
        "chunk_text": "Open your order page and click Cancel.",
        "search_text": "Overview Open your order page and click Cancel.",
    }
    v1 = store.corpus_version([dict(base_chunk)])

    stale_chunk = dict(base_chunk, is_current="False")
    assert store.corpus_version([stale_chunk]) != v1

    redated_chunk = dict(base_chunk, effective_date="2026-06-01")
    assert store.corpus_version([redated_chunk]) != v1

    monkeypatch.setattr(store.vectors, "EMBED_MODEL", "BAAI/bge-large-en-v1.5")
    assert store.corpus_version([dict(base_chunk)]) != v1
