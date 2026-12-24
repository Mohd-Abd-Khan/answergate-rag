"""Shared helpers for the ground-truth and evaluation scripts.

Everything under eval/ imports this first. It puts the repository root on sys.path so the
numbered pipeline modules (whose names start with a digit and therefore cannot be imported
with a plain `import`) are reachable via importlib, and it centralises the hashing,
JSONL and manifest plumbing so every artifact is stamped the same way.

Nothing expensive runs at import time: chromadb and the models are only touched by the
scripts that actually retrieve.
"""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_pre = import_module("02_preprocessing")
normalise, surface = _pre.normalise, _pre.surface

SEED = 13
BOOTSTRAP_SEED = 13
SCHEMA_VERSION = "1.0"

SPLITS_PATH = EVAL_DIR / "splits.jsonl"
SPLIT_MANIFEST_PATH = EVAL_DIR / "split_manifest.json"
CORPUS_BUILD_MANIFEST_PATH = EVAL_DIR / "corpus_build_manifest.json"
GROUND_TRUTH_MANIFEST_PATH = EVAL_DIR / "ground_truth_manifest.json"
NEGATIVE_MANIFEST_PATH = EVAL_DIR / "negative_ground_truth_manifest.json"
DOCUMENTS_JSON = ROOT / "documents.json"

VALID_SPLITS = ("corpus", "dev", "test")
DEV_GROUPS_PER_INTENT = 20
TEST_GROUPS_PER_INTENT = 30


# --------------------------------------------------------------------------- hashing
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def canonical_json(obj):
    """Stable serialisation used for row_uid and for hashing manifests."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_obj(obj):
    return sha256_text(canonical_json(obj))


# --------------------------------------------------------------------------- io
def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    return path


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path, fieldnames, rows):
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


# --------------------------------------------------------------------------- provenance
def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def find_csv():
    """The same selection rule 01_documents.py uses: largest CSV in data/."""
    docs_mod = import_module("01_documents")
    return docs_mod.find_csv()


def dataset_sha256():
    return sha256_file(find_csv())


# --------------------------------------------------------------------------- splits
def group_key(intent, question):
    """The atomic split unit: (intent, normalised instruction)."""
    return f"{intent}\x1f{normalise(question)}"


def group_id(intent, question):
    return sha256_text(group_key(intent, question))[:16]


def row_uid(source_row_id, instruction, response, intent, category):
    return sha256_obj({
        "source_row_id": int(source_row_id),
        "instruction": str(instruction),
        "response": str(response),
        "intent": str(intent),
        "category": str(category),
    })


def load_splits(path=SPLITS_PATH):
    if not Path(path).exists():
        raise SystemExit(f"Missing split file: {path}\nRun: python eval/generate_splits.py --force")
    return read_jsonl(path)


def load_split_manifest(path=SPLIT_MANIFEST_PATH):
    if not Path(path).exists():
        raise SystemExit(f"Missing split manifest: {path}\n"
                         f"Run: python eval/generate_splits.py --force")
    return read_json(path)


def verify_dataset_matches_manifest(manifest, csv_path=None):
    """Guard against evaluating one dataset with another dataset's split."""
    csv_path = Path(csv_path) if csv_path else Path(find_csv())
    actual = sha256_file(csv_path)
    expected = manifest.get("source_csv_sha256")
    if actual != expected:
        raise SystemExit(
            "Dataset does not match the split manifest.\n"
            f"  csv           : {csv_path}\n"
            f"  actual sha256 : {actual}\n"
            f"  manifest      : {expected}\n"
            "Regenerate the split (python eval/generate_splits.py --force) or restore the "
            "original CSV. Continuing would silently mix a split with a different dataset.")
    return actual


# --------------------------------------------------------------------------- documents
def load_documents(path=DOCUMENTS_JSON):
    if not Path(path).exists():
        raise SystemExit(f"Missing {path}. Run: python 05_create_chroma_store.py --reset")
    return read_json(path)


def intent_to_document(documents):
    """Strict 1:1 intent -> document_id mapping, derived, never hard-coded."""
    mapping, seen_docs = {}, {}
    for doc in documents:
        intent, did = doc["intent"], str(doc["document_id"])
        if intent in mapping:
            raise SystemExit(f"Intent {intent!r} maps to more than one document "
                             f"({mapping[intent]} and {did}); ground truth would be ambiguous.")
        if did in seen_docs:
            raise SystemExit(f"Document {did} claimed by two intents "
                             f"({seen_docs[did]!r} and {intent!r}).")
        mapping[intent] = did
        seen_docs[did] = intent
    return mapping


def category_to_documents(documents):
    out = {}
    for doc in documents:
        out.setdefault(doc["category"], []).append(str(doc["document_id"]))
    return {k: sorted(v, key=int) for k, v in out.items()}


def corpus_version_from_store():
    """Read the fingerprint out of the built store without loading any model."""
    import sqlite3

    db = ROOT / "chroma_db" / "chroma.sqlite3"
    if not db.exists():
        return None
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute(
            "select m.string_value from embedding_metadata m "
            "join embeddings e on e.id = m.id "
            "where e.embedding_id = '__corpus_meta__' and m.key = 'version'").fetchone()
    finally:
        con.close()
    return row[0] if row else None


# --------------------------------------------------------------------------- metrics
def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=BOOTSTRAP_SEED):
    """Deterministic percentile bootstrap. Same seed -> same interval, every run."""
    import numpy as np

    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return [None, None]
    rs = np.random.default_rng(seed)
    means = v[rs.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 4), round(float(hi), 4)]


def classification_metrics(tp, fp, tn, fn):
    """Positive class = 'answerable and answered'."""
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    balanced = (recall + tnr) / 2
    # An out-of-scope question that got answered, and an answerable one that got refused.
    false_answer_rate = fp / (fp + tn) if (fp + tn) else 0.0
    false_refusal_rate = fn / (fn + tp) if (fn + tp) else 0.0
    return dict(
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        balanced_accuracy=round(balanced, 4),
        specificity=round(tnr, 4),
        false_answer_rate=round(false_answer_rate, 4),
        false_refusal_rate=round(false_refusal_rate, 4),
        confusion_matrix=dict(true_positive=int(tp), false_positive=int(fp),
                              true_negative=int(tn), false_negative=int(fn)),
        n_positive=int(tp + fn),
        n_negative=int(tn + fp),
        n_total=int(total),
    )


def score_stats(values):
    import numpy as np

    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return dict(n=0)
    return dict(n=int(v.size), mean=round(float(v.mean()), 4),
                median=round(float(np.median(v)), 4),
                p10=round(float(np.percentile(v, 10)), 4),
                p90=round(float(np.percentile(v, 90)), 4),
                min=round(float(v.min()), 4), max=round(float(v.max()), 4))


def runtime_config():
    """The retrieval/context settings a result file must record to be reproducible."""
    vectors = import_module("04_vector_representation")
    context_mod = import_module("06_retrieve_context")
    return dict(
        embedding_model=vectors.EMBED_MODEL,
        reranker_model=vectors.RERANK_MODEL,
        retrieval=dict(candidate_k=vectors.CANDIDATE_K, rerank_pool=vectors.RERANK_POOL,
                       top_k=vectors.TOP_K),
        context=dict(min_score_ratio=context_mod.MIN_SCORE_RATIO,
                     max_sources=context_mod.MAX_SOURCES,
                     max_per_doc=context_mod.MAX_PER_DOC,
                     context_tokens=context_mod.CONTEXT_TOKENS),
    )
