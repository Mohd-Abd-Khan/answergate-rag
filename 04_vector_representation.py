"""Retrieval: Chroma (dense) + BM25 (lexical) -> RRF -> cross-encoder -> documents.

The lab embedded every chunk at import time, upserted the vectors into Chroma, and then
searched the in-process numpy matrix instead. Chroma was write-only, so the persistence it
appeared to provide did not exist, and every process start paid for re-embedding the whole
corpus. Here the store is built once by 05 and this module only reads it - which is what
makes the deployed app start in seconds instead of minutes.

Scoring changes:

**RRF instead of `0.4*BM25 + 0.6*embeddings`.** Min-max normalising two score vectors
rescales them per query and is dominated by the noise floor, and the 0.6 weight has to be
retuned whenever the corpus changes. Rank fusion has neither problem.

**A cross-encoder rerank stage**, which reads query and passage together rather than
separately. On this kind of corpus it is the single largest quality gain available.

**Chunk scores are collapsed to documents.** Returning the top k chunks and reading
document ids off them lets one document occupy every slot - "top 5 documents" turns out to
be top 1 - and lets a long document out-compete a short one on chunk count rather than
relevance.
"""
import _bootstrap  # noqa: F401  - must precede chromadb

import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

preprocessing = import_module("02_preprocessing")
normalise, surface = preprocessing.normalise, preprocessing.surface

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "chroma_db"))
COLLECTION_NAME = "support_docs"
META_ID = "__corpus_meta__"

# Both models are ~130 MB and ~90 MB. Streamlit Community Cloud gives roughly 1 GB of RAM,
# and bge-base (440 MB) plus torch does not reliably fit. bge-small is the best retrieval
# quality that does. Whatever is set here must match what built the store.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CANDIDATE_K = 60
RERANK_POOL = 40
TOP_K = 5


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(EMBED_MODEL)
    m.max_seq_length = 256
    return m


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL, max_length=512)


def encode_passages(texts):
    return get_embedder().encode([surface(t) for t in texts], batch_size=64,
                                 convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False)


def encode_queries(texts):
    """BGE wants an instruction prefix on the query side only; omitting it costs recall."""
    return get_embedder().encode([BGE_QUERY_PREFIX + surface(t) for t in texts],
                                 batch_size=64, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)


def to_prob(x):
    """Cross-encoder output onto 0..1.

    Recent sentence-transformers applies a sigmoid inside predict() for single-label
    models while older versions return logits. Applying it blindly squashes an already
    calibrated range into 0.5..0.73 and silently ruins the abstention gate in 07, so the
    range is detected rather than assumed.
    """
    import numpy as np

    a = np.asarray(x, dtype=float)
    if a.size and (a.min() < 0.0 or a.max() > 1.0):
        return 1.0 / (1.0 + np.exp(-a))
    return a


def get_client():
    DB_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DB_PATH),
                                     settings=Settings(anonymized_telemetry=False))


class Index:
    """Loaded once per process and reused for every request."""

    def __init__(self):
        self.client = get_client()
        self.col = self.client.get_or_create_collection(COLLECTION_NAME)
        got = self.col.get(include=["documents", "metadatas"])

        self.chunks, self.version = [], "unknown"
        for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            m = dict(meta or {})
            if cid == META_ID:
                self.version = m.get("version", "unknown")
                continue
            m["is_current"] = str(m.get("is_current", "True")) == "True"
            self.chunks.append(dict(chunk_id=cid, chunk_text=doc, **m))

        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.ids = [c["chunk_id"] for c in self.chunks]
        # Chroma has no lexical index; rebuilding BM25 from the stored chunks costs
        # milliseconds at startup and avoids a second store.
        self.bm25 = BM25Okapi(
            [normalise(f"{c.get('section','')} {c['chunk_text']}").split() for c in self.chunks]
        ) if self.chunks else None

    def __len__(self):
        return len(self.chunks)

    def _reconnect(self):
        """A --reset rebuild drops the collection under a running app; re-resolve by name
        rather than surfacing a NotFoundError with a bare UUID that looks like corruption."""
        self.client = get_client()
        self.col = self.client.get_or_create_collection(COLLECTION_NAME)

    def dense(self, query, k):
        qv = encode_queries([query])[0].tolist()
        n = min(k + 1, max(len(self.ids), 1))
        try:
            res = self.col.query(query_embeddings=[qv], n_results=n, include=["distances"])
        except Exception:
            self._reconnect()
            res = self.col.query(query_embeddings=[qv], n_results=n, include=["distances"])
        return [(cid, 1.0 - float(d))
                for cid, d in zip(res["ids"][0], res["distances"][0]) if cid != META_ID][:k]

    def lexical(self, query, k):
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(normalise(query).split())
        # deterministic ties: score descending, then id ascending. np.argsort(...)[::-1]
        # reverses the stable order and resolves ties toward late rows, which matters a
        # great deal when BM25 returns a long tail of zeros.
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.ids[i], float(scores[i])) for i in order]


def rrf(rankings, k_const=60):
    fused = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k_const + rank)
    return fused


def rerank(index, query, chunk_ids):
    if not chunk_ids:
        return []
    pairs = [(surface(query), index.by_id[c]["chunk_text"]) for c in chunk_ids]
    scores = to_prob(get_reranker().predict(pairs, batch_size=32, show_progress_bar=False))
    return sorted(zip(chunk_ids, (float(s) for s in scores)), key=lambda t: (-t[1], t[0]))


def to_documents(index, scored_chunks, k):
    best = {}
    for cid, score in scored_chunks:
        row = index.by_id[cid]
        key = row.get("parent_document_id", row["document_id"])
        if key not in best or score > best[key][0]:
            best[key] = (score, cid)
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:k]
    return [dict(document_id=d, score=s, chunk_id=c) for d, (s, c) in ordered]


def hybrid_search(index, query, k=TOP_K, mode="full"):
    dense = index.dense(query, CANDIDATE_K)
    lex = index.lexical(query, CANDIDATE_K)

    if mode == "dense":
        return to_documents(index, dense, k)
    if mode == "bm25":
        return to_documents(index, lex, k)

    fused = rrf([[c for c, _ in lex], [c for c, _ in dense]])
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    if mode == "rrf":
        return to_documents(index, ordered[:CANDIDATE_K], k)

    return to_documents(index, rerank(index, query, [c for c, _ in ordered[:RERANK_POOL]]), k)
