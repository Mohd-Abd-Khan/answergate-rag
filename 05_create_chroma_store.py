"""Build the Chroma store. Run this locally, then commit chroma_db/ to the repository.

    python 05_create_chroma_store.py --reset
    python 05_create_chroma_store.py --sim 0.84 --sample 300

Streamlit Community Cloud has no GPU and a modest memory budget, so distilling 26,872 rows
there is not viable - and its filesystem resets on every restart, so anything built at
runtime would be rebuilt again and again. Building offline and committing the store means
the deployed app only loads it.

The store is written next to this file. The lab hard-coded an absolute Windows path, which
is why its chroma_db could never be regenerated on anyone else's machine.

The documents come from 01_documents.py, which reads only the rows eval/splits.jsonl labels
`corpus`. Every build therefore records which split and which build manifest produced it, in
eval/results/corpus_build_result.json - a store whose provenance is unknown cannot be used
to report an evaluation number.
"""
import _bootstrap  # noqa: F401  - must precede chromadb

import argparse
import collections
import hashlib
import json
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import pandas as pd

docs_mod = import_module("01_documents")
chunking = import_module("03_chunking")
vectors = import_module("04_vector_representation")

ROOT = Path(__file__).resolve().parent
BUILD_RESULT_PATH = ROOT / "eval" / "results" / "corpus_build_result.json"


def corpus_version(chunks):
    """Fingerprint of the indexed content, metadata, and embedding model.

    Cached answers in 08 are only valid for the corpus that produced them. When a document,
    its metadata (such as is_current or effective_date), or the embedding model changes, this
    hash changes and every entry stamped with the old one stops matching - which is the
    difference between a cache and a stale-answer generator.
    """
    h = hashlib.sha256()
    h.update(vectors.EMBED_MODEL.encode())
    for c in sorted(chunks, key=lambda r: r["chunk_id"]):
        h.update(c["chunk_id"].encode())
        h.update(c["chunk_text"].encode())
        meta = {k: v for k, v in c.items() if k not in ("chunk_text", "search_text")}
        h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def sha256_file(path):
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=float, default=0.86)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--max-sentences", type=int, default=120)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    previous_version = None
    try:
        col = vectors.get_client().get_or_create_collection(vectors.COLLECTION_NAME)
        got = col.get(ids=[vectors.META_ID], include=["metadatas"])
        if got["ids"]:
            previous_version = (got["metadatas"][0] or {}).get("version")
    except Exception:
        previous_version = None

    print(f"embedding model: {vectors.EMBED_MODEL}")
    embedder = vectors.get_embedder()

    t0 = time.perf_counter()
    documents = docs_mod.build_documents(embedder, sample=args.sample, sim=args.sim,
                                         max_sentences=args.max_sentences)
    print(f"distilled {len(documents)} documents in {time.perf_counter()-t0:.0f}s")

    chunks = chunking.build_chunks(documents, embedder.tokenizer)
    version = corpus_version(chunks)

    print(f"embedding {len(chunks)} chunks")
    emb = vectors.encode_passages([c["search_text"] for c in chunks])

    client = vectors.get_client()
    if args.reset:
        try:
            client.delete_collection(vectors.COLLECTION_NAME)
        except Exception:
            pass
    col = client.get_or_create_collection(vectors.COLLECTION_NAME,
                                          metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["chunk_text"] for c in chunks],
        embeddings=emb.tolist(),
        metadatas=[{k: v for k, v in c.items()
                    if k not in ("chunk_id", "chunk_text", "search_text")} for c in chunks],
    )
    col.upsert(ids=[vectors.META_ID], documents=[json.dumps({"version": version})],
               embeddings=[[0.0] * emb.shape[1]],
               metadatas=[{"kind": "meta", "version": version}])

    existing = set(col.get(include=[])["ids"])
    new_ids = {c["chunk_id"] for c in chunks} | {vectors.META_ID}
    orphans = list(existing - new_ids)
    if orphans:
        col.delete(ids=orphans)

    (ROOT / "documents.json").write_text(json.dumps(documents, indent=2), encoding="utf-8")

    per_doc = pd.Series([len(chunking.pack_sentences(sum(d["sections"].values(), []),
                                                     embedder.tokenizer)) for d in documents])
    words = pd.Series([sum(len(s.split()) for sec in d["sections"].values() for s in sec)
                       for d in documents])
    sections = pd.Series([s for d in documents for s in d["sections"]]).value_counts().to_dict()

    chunks_by_intent = collections.Counter()
    by_doc = {d["document_id"]: d["intent"] for d in documents}
    for c in chunks:
        chunks_by_intent[by_doc[c["document_id"]]] += 1
    chunks_by_section = collections.Counter(c["section"] for c in chunks)

    split_manifest_path = docs_mod.SPLIT_MANIFEST_PATH
    build_manifest_path = docs_mod.CORPUS_BUILD_MANIFEST_PATH
    result = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_csv_path=str(Path(docs_mod.find_csv()).relative_to(ROOT).as_posix()),
        source_csv_sha256=sha256_file(docs_mod.find_csv()),
        split_manifest_sha256=sha256_file(split_manifest_path),
        corpus_build_manifest_sha256=sha256_file(build_manifest_path),
        previous_corpus_version=previous_version,
        corpus_version=version,
        embedding_model=vectors.EMBED_MODEL,
        reranker_model=vectors.RERANK_MODEL,
        document_count=len(documents),
        chunk_count=len(chunks),
        embedding_dimension=int(emb.shape[1]),
        documents_by_intent={d["intent"]: d["document_id"] for d in documents},
        chunks_by_intent=dict(sorted(chunks_by_intent.items())),
        chunks_by_section=dict(sorted(chunks_by_section.items())),
        sentences_by_intent={d["intent"]: sum(len(v) for v in d["sections"].values())
                             for d in documents},
        corpus_rows_by_intent={d["intent"]: d["corpus_source_row_count"] for d in documents},
        build_parameters=dict(sample=args.sample, sim=args.sim,
                              max_sentences=args.max_sentences, reset=bool(args.reset),
                              build_split=docs_mod.BUILD_SPLIT, build_seed=13),
        collection=vectors.COLLECTION_NAME,
        store_path=str(vectors.DB_PATH),
    )
    BUILD_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BUILD_RESULT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")

    print("\n" + "=" * 58)
    print(f"collection : {vectors.COLLECTION_NAME}   dim {emb.shape[1]}")
    print(f"documents  : {len(documents)}")
    print(f"chunks     : {len(chunks)}   median {per_doc.median():.0f}/doc   max {per_doc.max()}")
    print(f"words/doc  : median {words.median():.0f}")
    print(f"sections   : {sections}")
    print(f"version    : {version}   (previous: {previous_version})")
    print(f"store      : {vectors.DB_PATH}")
    print(f"build split: {docs_mod.BUILD_SPLIT} only")
    print(f"result     : {BUILD_RESULT_PATH.relative_to(ROOT)}")
    print("=" * 58)

    if per_doc.median() > 25:
        print("\nDocuments are large. Lower --sim (try 0.84) or --max-sentences.")
    elif per_doc.median() < 4:
        print("\nDocuments are very small; dedupe may be too aggressive. Try --sim 0.90.")
    print("\nNow commit chroma_db/ and documents.json, then deploy.")


if __name__ == "__main__":
    main()
