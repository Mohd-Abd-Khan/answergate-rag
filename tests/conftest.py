"""Shared fixtures. Nothing here loads a model, a store, or calls an external API."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

for path in (str(ROOT), str(EVAL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import _evalcommon as C  # noqa: E402


def _require(path, hint):
    if not Path(path).exists():
        pytest.skip(f"{Path(path).name} not built yet - {hint}")
    return path


@pytest.fixture(scope="session")
def common():
    return C


@pytest.fixture(scope="session")
def split_rows():
    _require(C.SPLITS_PATH, "run: python eval/generate_splits.py --force")
    return C.read_jsonl(C.SPLITS_PATH)


@pytest.fixture(scope="session")
def split_manifest():
    _require(C.SPLIT_MANIFEST_PATH, "run: python eval/generate_splits.py --force")
    return C.read_json(C.SPLIT_MANIFEST_PATH)


@pytest.fixture(scope="session")
def documents():
    _require(C.DOCUMENTS_JSON, "run: python 05_create_chroma_store.py --reset")
    return C.load_documents()


@pytest.fixture(scope="session")
def corpus_build_manifest():
    _require(C.CORPUS_BUILD_MANIFEST_PATH, "run: python 05_create_chroma_store.py --reset")
    return C.read_json(C.CORPUS_BUILD_MANIFEST_PATH)


@pytest.fixture(scope="session")
def ground_truth():
    out = {}
    for split in ("dev", "test"):
        path = EVAL_DIR / f"retrieval_ground_truth_{split}.jsonl"
        _require(path, "run: python eval/export_ground_truth.py")
        out[split] = C.read_jsonl(path)
    return out


@pytest.fixture(scope="session")
def negatives():
    out = {}
    for split in ("dev", "test"):
        path = EVAL_DIR / f"out_of_scope_ground_truth_{split}.jsonl"
        _require(path, "run: python eval/generate_negative_ground_truth.py --force")
        out[split] = C.read_jsonl(path)
    return out
