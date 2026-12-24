"""The split is the foundation of every downstream number. If it is wrong, nothing else
measured in this project means anything, so these run first and check it exhaustively."""
import collections

import generate_splits


def test_split_is_deterministic(common, split_rows, split_manifest):
    """Regenerating from the same CSV and seed must reproduce the file exactly."""
    csv_path = common.find_csv()
    fresh_rows, fresh_manifest, _ = generate_splits.generate(
        csv_path, seed=split_manifest["seed"])
    fresh = generate_splits.to_output_rows(fresh_rows)

    assert common.canonical_json(fresh) == common.canonical_json(split_rows)
    assert fresh_manifest["counts_by_split"] == split_manifest["counts_by_split"]
    assert fresh_manifest["group_counts_by_split"] == split_manifest["group_counts_by_split"]


def test_every_row_assigned_once(split_rows, split_manifest):
    ids = [r["source_row_id"] for r in split_rows]
    assert len(ids) == split_manifest["raw_row_count"]
    assert len(set(ids)) == len(ids), "duplicate source_row_id"
    assert sorted(ids) == list(range(len(ids))), "source_row_id is not a dense 0..n-1 range"

    uids = [r["row_uid"] for r in split_rows]
    assert len(set(uids)) == len(uids), "row_uid collision"

    assert {r["split"] for r in split_rows} == {"corpus", "dev", "test"}


def test_no_group_crosses_splits(split_rows):
    by_group = collections.defaultdict(set)
    by_key = collections.defaultdict(set)
    for r in split_rows:
        by_group[r["split_group_id"]].add(r["split"])
        by_key[(r["intent"], r["normalized_question"])].add(r["split"])

    crossing = {g for g, s in by_group.items() if len(s) > 1}
    assert not crossing, f"{len(crossing)} split_group_id value(s) appear in >1 split"

    crossing_keys = {k for k, s in by_key.items() if len(s) > 1}
    assert not crossing_keys, (f"{len(crossing_keys)} (intent, normalized_question) key(s) "
                               f"cross splits")


def test_exact_dev_group_count_per_intent(common, split_rows):
    groups = collections.defaultdict(set)
    for r in split_rows:
        if r["split"] == "dev":
            groups[r["intent"]].add(r["split_group_id"])
    assert groups, "no dev rows at all"
    for intent, gids in sorted(groups.items()):
        assert len(gids) == common.DEV_GROUPS_PER_INTENT, (
            f"{intent}: {len(gids)} dev groups, expected {common.DEV_GROUPS_PER_INTENT}")


def test_exact_test_group_count_per_intent(common, split_rows):
    groups = collections.defaultdict(set)
    for r in split_rows:
        if r["split"] == "test":
            groups[r["intent"]].add(r["split_group_id"])
    assert groups, "no test rows at all"
    for intent, gids in sorted(groups.items()):
        assert len(gids) == common.TEST_GROUPS_PER_INTENT, (
            f"{intent}: {len(gids)} test groups, expected {common.TEST_GROUPS_PER_INTENT}")


def test_all_intents_in_all_splits(split_rows, split_manifest):
    by_intent = collections.defaultdict(set)
    for r in split_rows:
        by_intent[r["intent"]].add(r["split"])
    assert len(by_intent) == split_manifest["unique_intent_count"]
    for intent, splits in sorted(by_intent.items()):
        missing = {"corpus", "dev", "test"} - splits
        assert not missing, f"{intent} is missing split(s): {sorted(missing)}"


def test_normalized_question_is_the_group_key(common, split_rows):
    for r in split_rows[:2000]:
        assert r["normalized_question"] == common.normalise(r["question"])
        assert r["split_group_id"] == common.group_id(r["intent"], r["question"])


def test_manifest_matches_dataset(common, split_manifest):
    assert common.dataset_sha256() == split_manifest["source_csv_sha256"]
