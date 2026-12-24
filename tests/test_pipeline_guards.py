"""Guards on the evaluation protocol itself.

These read the scripts and the saved result files. They exist because the failure modes they
cover - calibrating on test, tuning a threshold on the set you then report, letting a cache
answer an evaluation query - do not raise exceptions. They just produce good-looking numbers.
"""
import ast
import json
from pathlib import Path

import pytest


def imported_modules(path):
    """Every module a script actually imports, including importlib.import_module("04_...").

    Scanning raw text would trip over prose - these files discuss 07_prompting.py in their
    docstrings precisely because they deliberately avoid calling it - so the check has to
    look at the syntax tree, not the characters.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name == "import_module" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    modules.add(arg.value)
    return modules


def called_names(path):
    """Names of everything called in a script (bare names and attribute calls)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name:
                names.add(name)
    return names

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

EVALUATION_SCRIPTS = [
    ROOT / "calibrate.py",
    EVAL_DIR / "evaluate_retrieval.py",
    EVAL_DIR / "evaluate_answerability.py",
]

SUMMARY_GLOBS = ["abstention_dev_summary.json", "retrieval_*_summary.json",
                 "answerability_*_summary.json"]


def summaries():
    found = []
    for pattern in SUMMARY_GLOBS:
        found.extend(sorted(RESULTS_DIR.glob(pattern)))
    return found


def test_calibration_uses_dev_files_only():
    source = (ROOT / "calibrate.py").read_text(encoding="utf-8")

    assert "retrieval_ground_truth_dev.jsonl" in source
    assert "out_of_scope_ground_truth_dev.jsonl" in source
    assert "retrieval_ground_truth_test.jsonl" not in source, "calibrate.py references test data"
    assert "out_of_scope_ground_truth_test.jsonl" not in source

    # The old version sampled positives from the raw CSV, which is the leak this replaces.
    assert "read_csv" not in source, "calibrate.py must not read the raw CSV for positives"

    code = "\n".join(line for line in source.splitlines()
                     if not line.strip().startswith("#"))
    assert 'split="dev"' in code or "split='dev'" in code


def test_test_evaluator_does_not_tune_threshold():
    source = (EVAL_DIR / "evaluate_answerability.py").read_text(encoding="utf-8")

    assert "abstention_dev_summary.json" in source, "the threshold must come from dev"
    assert "threshold_tuned_here=False" in source
    for forbidden in ("select_threshold", "best_balanced", "argmax"):
        assert forbidden not in source, f"{forbidden!r} suggests the test evaluator fits a threshold"

    summary_path = RESULTS_DIR / "answerability_test_summary.json"
    if not summary_path.exists():
        pytest.skip("test answerability not run yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["threshold_tuned_here"] is False
    assert summary["threshold_source"].endswith("abstention_dev_summary.json")

    dev = json.loads((RESULTS_DIR / "abstention_dev_summary.json").read_text(encoding="utf-8"))
    assert summary["threshold_used"] == dev["selected_abstain_floor"], (
        "the test run used a different threshold than the one dev selected")


def test_result_files_include_corpus_version(common):
    found = summaries()
    if not found:
        pytest.skip("no result summaries yet")
    store_version = common.corpus_version_from_store()
    for path in found:
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary.get("corpus_version"), f"{path.name} has no corpus_version"
        if store_version:
            assert summary["corpus_version"] == store_version, (
                f"{path.name} was produced against a different corpus than the current store")


def test_evaluation_disables_cache():
    """No evaluation path may import the memory layer or construct a semantic cache.

    The cache would let one evaluation query be answered from another query's stored
    result, which makes the score depend on the order the queries happen to run in.
    """
    for script in EVALUATION_SCRIPTS:
        modules = imported_modules(script)
        for forbidden in ("08_memory", "09_assistant"):
            assert forbidden not in modules, f"{script.name} imports {forbidden}"
        assert "SemanticCache" not in called_names(script), (
            f"{script.name} constructs a SemanticCache")

    found = summaries()
    if not found:
        pytest.skip("no result summaries yet")
    for path in found:
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary.get("semantic_cache_used") is False, f"{path.name}"


def test_evaluation_does_not_call_an_external_llm():
    for script in EVALUATION_SCRIPTS:
        modules = imported_modules(script)
        for forbidden in ("07_prompting", "openai", "groq"):
            assert forbidden not in modules, f"{script.name} imports {forbidden}"

        calls = called_names(script)
        for forbidden in ("answer_question", "chat_json", "OpenAI", "Groq"):
            assert forbidden not in calls, f"{script.name} calls {forbidden}"

    for path in summaries():
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary.get("external_llm_called") is False, f"{path.name}"


def test_abstain_floor_is_backed_by_a_persisted_dev_result():
    summary_path = RESULTS_DIR / "abstention_dev_summary.json"
    if not summary_path.exists():
        pytest.skip("calibration not run yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["split"] == "dev"
    assert summary["limited_to"] is None, "the saved calibration came from a --limit debug run"
    assert isinstance(summary["selected_abstain_floor"], (int, float))
    assert summary["positive_count"] == 540
    assert summary["negative_count"] == 80

    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ABSTAIN_FLOOR="):
                value = float(line.split("=", 1)[1].strip())
                assert abs(value - summary["selected_abstain_floor"]) < 1e-6, (
                    ".env ABSTAIN_FLOOR does not match the persisted dev calibration")
                break


def test_threshold_is_not_hard_coded_in_multiple_places():
    """07_prompting.py reads it from the environment; nothing else may pin a value."""
    prompting = (ROOT / "07_prompting.py").read_text(encoding="utf-8")
    assert 'os.getenv("ABSTAIN_FLOOR"' in prompting

    for script in EVALUATION_SCRIPTS:
        source = script.read_text(encoding="utf-8")
        assert "ABSTAIN_FLOOR = 0." not in source
        assert "ABSTAIN_FLOOR=0." not in source.replace('f"ABSTAIN_FLOOR={threshold:.4f}"', "")


def test_official_test_retrieval_run_is_full_mode():
    path = RESULTS_DIR / "retrieval_test_full_summary.json"
    if not path.exists():
        pytest.skip("test retrieval not run yet")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["mode"] == "full"
    assert summary["split"] == "test"
    assert summary["official"] is True
    assert summary["limited_to"] is None
    assert summary["query_count"] == 810


def test_cache_handles_truncated_and_invalid_json():
    """Fix 2: Cache must not crash on malformed or truncated sources JSON."""
    from importlib import import_module
    memory = import_module("08_memory")
    cache = memory.SemanticCache("test_version", enabled=False)

    unpacked = cache._unpack({"answer": "test", "sources": '{"truncated": [1, 2'}, 1.0)
    assert unpacked["sources"] == []
    assert unpacked["answer"] == "test"

    unpacked_valid = cache._unpack({"answer": "test", "sources": '[{"id": 1}]'}, 1.0)
    assert unpacked_valid["sources"] == [{"id": 1}]
