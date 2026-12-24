"""Build one knowledge-base document per intent from the raw dataset.

The lab hand-wrote five documents. Here 26,872 rows have to become a knowledge base, and
the obvious approach - take the longest response per intent - is the wrong one. In this
dataset responses are model-generated and padded with apology and empathy, so length
tracks verbosity, not information: the opening 45 words of the longest answer are usually
pure apology while the actual steps start later. It also throws away ~999 of the ~1000
responses per intent, and those are not paraphrases of each other. One mentions live chat,
another the phone line, another the account dashboard. That is real coverage.

Approach: take every response, split to sentences, strip boilerplate, drop exact
duplicates, then drop sentences too similar to one already kept. What survives is grouped
into sections so the chunker in 03 has a boundary that means something.

**Only rows labelled `corpus` in eval/splits.jsonl are read.** Every held-out question and
every duplicate of it is excluded before the response pool is formed, so a dev or test
question's paired answer can never be distilled into the index. Without this the evaluation
measures the corpus answering itself. There is deliberately no fallback to the full CSV: a
missing or mismatched split file raises, because silently reverting to all 26,872 rows would
recreate exactly the leakage this guards against.

Nothing here runs at import time - 05_create_chroma_store.py calls build_documents() once,
offline. The deployed app never imports this module.
"""
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import pandas as pd

preprocessing = import_module("02_preprocessing")
surface = preprocessing.surface

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SPLIT_PATH = ROOT / "eval" / "splits.jsonl"
SPLIT_MANIFEST_PATH = ROOT / "eval" / "split_manifest.json"
CORPUS_BUILD_MANIFEST_PATH = ROOT / "eval" / "corpus_build_manifest.json"
BUILD_SPLIT = "corpus"

BOILER = re.compile(
    r"\b((?:i'?m|i am) (?:sorry|here to (?:assist|help)|more than happy|truly sorry)|"
    r"i apologi[sz]e|i truly understand|i understand (?:that|your|how)|"
    r"(?:i am|i'?m) sorry to hear|i'?ve got you covered|"
    r"thank you for (?:reaching|contacting|your|choosing)|we appreciate|"
    r"don'?t hesitate|rest assured|we value your|your satisfaction is|"
    r"feel free to|happy to (?:assist|help)|here to (?:assist|help) you|"
    r"i am here to (?:guide|assist|help|support) you|i'?m here to (?:guide|assist|help|support)|"
    r"we (?:want|strive) to ensure|we are here to (?:listen|help|support)|"
    r"taking care of .* is of utmost importance|your responses will help|"
    r"we (?:greatly )?appreciate your (?:understanding|patience)|"
    r"we want to ensure (?:that )?you|to better understand|this will allow me to|"
    r"i can sense that|allow me to guide you|seamless experience|"
    r"every step of the way)\b", re.I)

SECTION_RULES = [
    ("Steps", re.compile(r"^\s*\d+[\.\)]|\b(click|go to|select|navigate|log ?in|sign in|"
                         r"enter|choose|locate|follow these|head to|open the|visit our)\b", re.I)),
    ("Channels", re.compile(r"\b(phone|hotline|live chat|email|dashboard|website|app|"
                            r"customer support|contact form|help ?desk|call us)\b", re.I)),
    ("Conditions", re.compile(r"\b(fee|charge|penalt|within \d+|business days?|deadline|"
                              r"eligib|policy|refund period|terms|unless|provided that|"
                              r"only if|cannot be|must be)\b", re.I)),
]
SECTION_ORDER = ["Overview", "Steps", "Channels", "Conditions"]


def find_csv():
    found = sorted(DATA_DIR.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not found:
        raise FileNotFoundError(f"No CSV in {DATA_DIR}")
    return found[0]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_split_assignment(split_path=SPLIT_PATH, manifest_path=SPLIT_MANIFEST_PATH,
                          csv_path=None):
    """source_row_id -> split, validated against the dataset that produced it.

    Raises on anything unexpected. A build that quietly proceeds with a partial or foreign
    split file produces a knowledge base whose leakage status is unknown, which is worse
    than no build at all.
    """
    split_path, manifest_path = Path(split_path), Path(manifest_path)
    if not manifest_path.exists() or not split_path.exists():
        raise SystemExit(
            f"Missing split artifacts ({split_path.name} / {manifest_path.name}).\n"
            "Run this first:  python eval/generate_splits.py --force\n"
            "The corpus must never be built from the full CSV - that is the leakage this "
            "split exists to prevent.")

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    csv_path = Path(csv_path) if csv_path else Path(find_csv())
    actual_sha = sha256_file(csv_path)
    if actual_sha != manifest.get("source_csv_sha256"):
        raise SystemExit(
            "The dataset does not match the split manifest.\n"
            f"  csv      : {csv_path.name}\n"
            f"  actual   : {actual_sha}\n"
            f"  manifest : {manifest.get('source_csv_sha256')}\n"
            "Regenerate the split for this dataset before building.")

    assignment, seen_uid = {}, set()
    with open(split_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = int(rec["source_row_id"])
            if rid in assignment:
                raise SystemExit(f"Duplicate source_row_id {rid} in {split_path.name}")
            if rec["split"] not in ("corpus", "dev", "test"):
                raise SystemExit(f"Row {rid} has invalid split {rec['split']!r}")
            if rec["row_uid"] in seen_uid:
                raise SystemExit(f"Duplicate row_uid at source_row_id {rid}")
            seen_uid.add(rec["row_uid"])
            assignment[rid] = rec["split"]

    expected_rows = manifest.get("raw_row_count")
    if len(assignment) != expected_rows:
        raise SystemExit(f"{split_path.name} covers {len(assignment)} rows, manifest says "
                         f"{expected_rows}. The split file is incomplete.")
    if sorted(assignment) != list(range(expected_rows)):
        raise SystemExit(f"{split_path.name} source_row_id values are not a dense "
                         f"0..{expected_rows - 1} range.")
    return assignment, manifest


def load_corpus_frame(split_path=SPLIT_PATH, manifest_path=SPLIT_MANIFEST_PATH):
    """The CSV, restricted to rows the split labels `corpus`, with row identity attached."""
    csv_path = find_csv()
    assignment, manifest = load_split_assignment(split_path, manifest_path, csv_path)

    raw = pd.read_csv(csv_path)
    if len(raw) != manifest["raw_row_count"]:
        raise SystemExit(f"CSV has {len(raw)} rows, the split manifest was built from "
                         f"{manifest['raw_row_count']}. Regenerate the split.")

    raw["source_row_id"] = range(len(raw))
    df = raw[["source_row_id", "instruction", "response", "intent", "category"]].dropna()
    if len(df) != len(raw):
        raise SystemExit("The CSV contains null values in the required columns; the split "
                         "was generated without dropping them. Regenerate the split.")
    df["category"] = df["category"].str.lower()
    df["split"] = df["source_row_id"].map(assignment)
    if df["split"].isna().any():
        raise SystemExit("Some CSV rows have no split assignment. Regenerate the split.")

    held_out = set(df.loc[df["split"] != BUILD_SPLIT, "source_row_id"])
    corpus = df[df["split"] == BUILD_SPLIT].copy()

    leaked = held_out & set(corpus["source_row_id"])
    if leaked:
        raise SystemExit(f"{len(leaked)} held-out row(s) reached the corpus frame.")
    if corpus.empty:
        raise SystemExit("The corpus split is empty.")

    missing = sorted(set(df.intent.unique()) - set(corpus.intent.unique()))
    if missing:
        raise SystemExit(f"Intent(s) with zero corpus rows: {missing}")

    return corpus, df, manifest, csv_path


def split_sentences(text, min_chars=25):
    parts = re.split(r"(?<=[.!?])\s+|\n+|(?<=:)\s+(?=\d[\.\)])", surface(text))
    return [p.strip() for p in parts if len(p.strip()) >= min_chars]


def section_of(sentence):
    for name, rx in SECTION_RULES:
        if rx.search(sentence):
            return name
    return "Overview"


def distil(responses, embedder, sim_threshold=0.86, max_sentences=120):
    sents = [s for r in responses for s in split_sentences(r) if not BOILER.search(s)]
    if not sents:
        return []

    seen, uniq = set(), []
    for s in sents:
        key = re.sub(r"[^a-z0-9 ]", "", s.lower())
        if key and key not in seen:
            seen.add(key)
            uniq.append(s)

    # Exact matching only removes about 12% here: the responses repeat in meaning while
    # varying the wording, so the semantic pass below does nearly all of the work.
    emb = embedder.encode(uniq, batch_size=128, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=False)
    keep = []
    for i in range(len(uniq)):
        if keep and float((emb[i] @ emb[keep].T).max()) >= sim_threshold:
            continue
        keep.append(i)
        if len(keep) >= max_sentences:
            break
    return [uniq[i] for i in keep]


def build_documents(embedder, sample=200, sim=0.86, max_sentences=120, verbose=True,
                    split_path=SPLIT_PATH, manifest_path=SPLIT_MANIFEST_PATH,
                    write_build_manifest=True,
                    build_manifest_path=CORPUS_BUILD_MANIFEST_PATH):
    corpus, full, split_manifest, csv_path = load_corpus_frame(split_path, manifest_path)

    held_out_ids = {s: set(full.loc[full["split"] == s, "source_row_id"].astype(int))
                    for s in ("dev", "test")}
    corpus_ids = set(corpus["source_row_id"].astype(int))

    rng = random.Random(13)
    documents = []
    sampled_by_intent = {}
    included_by_intent = {}
    intents = sorted(corpus.intent.unique())

    for did, intent in enumerate(intents):
        g = corpus[corpus.intent == intent]
        # Sampling a list of (row_id, response) draws the same positions as sampling the
        # responses alone - random.sample picks indices - so the pool is unchanged while
        # the exact rows that fed it stay auditable.
        pool = list(zip(g.source_row_id.astype(int).tolist(), g.response.tolist()))
        if len(pool) > sample:
            pool = rng.sample(pool, sample)

        sampled_ids = [rid for rid, _ in pool]
        stray = [rid for rid in sampled_ids if rid not in corpus_ids]
        if stray:
            raise SystemExit(f"{intent}: {len(stray)} sampled row(s) are not corpus rows.")
        for name, ids in held_out_ids.items():
            bad = sorted(set(sampled_ids) & ids)
            if bad:
                raise SystemExit(f"{intent}: {len(bad)} {name} row(s) entered the response "
                                 f"pool, e.g. {bad[:5]}. Aborting: this would leak.")

        sents = distil([r for _, r in pool], embedder, sim, max_sentences)
        buckets = {}
        for s in sents:
            buckets.setdefault(section_of(s), []).append(s)

        sampled_by_intent[intent] = sorted(sampled_ids)
        included_by_intent[intent] = int(len(g))

        documents.append(dict(
            document_id=str(did),
            parent_document_id=str(did),
            intent=intent,
            title=intent.replace("_", " ").title(),
            category=g.category.mode().iloc[0],
            effective_date="2025-01-01",
            is_current=True,
            build_split=BUILD_SPLIT,
            corpus_source_row_count=int(len(g)),
            corpus_group_count=int(g.instruction.map(preprocessing.normalise).nunique()),
            sampled_source_row_count=len(sampled_ids),
            sections={k: buckets[k] for k in SECTION_ORDER if k in buckets},
        ))
        if verbose:
            print(f"  [{did+1:>2}/{len(intents)}] {intent:<28} {len(sents):>4} sentences "
                  f"from {len(sampled_ids):>3} of {len(g):>5} corpus rows")

    if write_build_manifest:
        write_corpus_build_manifest(
            build_manifest_path, csv_path, split_manifest, manifest_path, corpus, full,
            sampled_by_intent, included_by_intent,
            dict(sample=sample, sim=sim, max_sentences=max_sentences, build_seed=13,
                 split_path=str(Path(split_path).relative_to(ROOT).as_posix())))

    return documents


def write_corpus_build_manifest(path, csv_path, split_manifest, split_manifest_path,
                                corpus, full, sampled_by_intent, included_by_intent,
                                build_parameters):
    """The auditable record of exactly which rows built the knowledge base."""
    sampled_all = sorted({rid for ids in sampled_by_intent.values() for rid in ids})
    dev_ids = sorted(full.loc[full["split"] == "dev", "source_row_id"].astype(int))
    test_ids = sorted(full.loc[full["split"] == "test", "source_row_id"].astype(int))

    overlap_dev = sorted(set(sampled_all) & set(dev_ids))
    overlap_test = sorted(set(sampled_all) & set(test_ids))
    if overlap_dev or overlap_test:
        raise SystemExit(f"Leakage detected before writing the build manifest: "
                         f"{len(overlap_dev)} dev and {len(overlap_test)} test rows sampled.")

    manifest = dict(
        schema_version="1.0",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        build_split=BUILD_SPLIT,
        build_seed=13,
        build_parameters=build_parameters,
        source_csv_path=str(Path(csv_path).relative_to(ROOT).as_posix()),
        source_csv_sha256=sha256_file(csv_path),
        split_manifest_sha256=sha256_file(split_manifest_path),
        split_manifest_created_at_utc=split_manifest.get("created_at_utc"),
        included_counts_by_intent=dict(sorted(included_by_intent.items())),
        sampled_counts_by_intent={k: len(v) for k, v in sorted(sampled_by_intent.items())},
        included_source_row_count=int(len(corpus)),
        excluded_dev_source_row_count=len(dev_ids),
        excluded_test_source_row_count=len(test_ids),
        sampled_source_row_count=len(sampled_all),
        included_source_row_ids=sorted(corpus["source_row_id"].astype(int)),
        excluded_dev_source_row_ids=dev_ids,
        excluded_test_source_row_ids=test_ids,
        sampled_source_row_ids_by_intent=dict(sorted(sampled_by_intent.items())),
        leakage_checks=dict(dev_rows_in_corpus_input=0, test_rows_in_corpus_input=0,
                            dev_rows_sampled=0, test_rows_sampled=0),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    return manifest
