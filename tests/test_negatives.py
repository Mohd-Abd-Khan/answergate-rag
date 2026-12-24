"""The out-of-scope ground truth."""
import collections


def test_negative_sets_are_disjoint(negatives):
    dev = {r["normalized_question"] for r in negatives["dev"]}
    test = {r["normalized_question"] for r in negatives["test"]}
    assert len(dev) == len(negatives["dev"]), "duplicate normalised question inside dev"
    assert len(test) == len(negatives["test"]), "duplicate normalised question inside test"
    overlap = dev & test
    assert not overlap, f"{len(overlap)} negative(s) appear in both splits: {sorted(overlap)[:3]}"


def test_negative_positive_no_overlap(ground_truth, negatives):
    positives = {r["normalized_question"] for recs in ground_truth.values() for r in recs}
    for split, records in negatives.items():
        clash = {r["normalized_question"] for r in records} & positives
        assert not clash, f"{split}: {len(clash)} negative(s) collide with a positive question"


def test_negative_counts_and_types(negatives):
    assert len(negatives["dev"]) == 80
    assert len(negatives["test"]) == 130

    expected_types = {"off_domain", "near_domain_uncovered",
                      "unsupported_capability", "unsafe_or_policy"}
    for split, records in negatives.items():
        types = collections.Counter(r["oos_type"] for r in records)
        assert set(types) == expected_types, f"{split} types: {sorted(types)}"
        assert min(types.values()) >= 12, f"{split} has an under-filled type: {dict(types)}"


def test_negatives_are_labelled_unreviewed(negatives):
    """Nobody reviewed these. The artifacts must say so rather than imply otherwise."""
    for split, records in negatives.items():
        for rec in records:
            assert rec["annotation_status"] == "auto_curated_unreviewed"
            assert rec["answerable"] is False
            assert rec["expected_behaviour"] == "refuse"


def test_negatives_are_readable(negatives):
    for split, records in negatives.items():
        for rec in records:
            words = rec["question"].split()
            assert len(words) >= 4, f"{rec['query_id']} is too short: {rec['question']!r}"
            assert rec["question"] == rec["question"].strip()


def test_legacy_negatives_were_migrated_with_provenance(common, negatives):
    legacy_path = common.EVAL_DIR / "negatives.txt"
    if not legacy_path.exists():
        return
    legacy = {common.normalise(l) for l in legacy_path.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")}
    all_records = negatives["dev"] + negatives["test"]
    migrated = {r["normalized_question"] for r in all_records
                if r["source"] == "migrated_from_negatives_txt"}
    assert legacy <= migrated, f"{len(legacy - migrated)} legacy negative(s) were dropped"
