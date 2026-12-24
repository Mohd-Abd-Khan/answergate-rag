"""Memory.

"Give the chatbot a memory" is two mechanisms, not one, and treating them as one is the
usual way this goes wrong.

**Conversation memory** makes follow-ups work. "And what about refunds?" retrieves nothing
on its own - there is no subject in it. History is used to rewrite the turn into a
standalone question *before* retrieval.

**Semantic cache** is what you asked for: a cache hit saves the Groq call (retrieval runs
first so 09_assistant.py can resolve the top document). Beyond cost it buys consistency, which
matters more in a support deployment - two users asking the same thing must not get two differently
worded answers.

They meet at one detail that is easy to get wrong: **the cache key is the rewritten
standalone question, never the raw turn.** Storing an answer under "and what about
refunds?" files it under a key that means nothing on its own, and the next user who types
those words in an unrelated conversation gets it back.

The cache lives in its own store (cache_db/) rather than in chroma_db/, so the knowledge
base stays a build artefact that can be committed while the cache stays local and
disposable.
"""
import _bootstrap  # noqa: F401  - must precede chromadb

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import chromadb
from chromadb.config import Settings

vectors = import_module("04_vector_representation")
prompting = import_module("07_prompting")
normalise = import_module("02_preprocessing").normalise

ROOT = Path(__file__).resolve().parent
CACHE_PATH = Path(os.getenv("CACHE_PATH", ROOT / "cache_db"))
CACHE_COLLECTION = "qa_cache"

# A hit serves a stored answer verbatim, so the bar is high on purpose. But a single global
# threshold cannot work here: calibrate.py measured genuinely different questions sitting as
# close as ~0.994, while paraphrases of the same need ("I want to cancel an order" vs. "how
# can I stop my order") can sit well below that. So the cache is intent-aware instead of
# similarity-only: CACHE_THRESHOLD alone is enough to hit, but a lower CACHE_THRESHOLD_SECONDARY
# is also enough *provided* the current query retrieves the same top document as the cached
# entry - i.e. the two questions resolve to the same piece of knowledge, not just similar
# wording. A loose cache answers one question with another's answer, confidently, and
# nothing in the logs shows it happened.
CACHE_THRESHOLD = float(os.getenv("CACHE_THRESHOLD", "0.93"))
CACHE_THRESHOLD_SECONDARY = float(os.getenv("CACHE_THRESHOLD_SECONDARY", "0.88"))
CACHE_TTL_DAYS = int(os.getenv("CACHE_TTL_DAYS", "30"))
HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 4000

DEICTIC = {"it", "its", "that", "this", "they", "them", "those", "these", "he", "she",
           "his", "her", "there", "then", "same", "one", "ones", "another", "also", "too"}


# --------------------------------------------------------------------------- history
@dataclass
class Turn:
    question: str
    answer: str
    standalone: str = ""
    sources: list = field(default_factory=list)
    ts: float = field(default_factory=time.time)


class Conversation:
    """Bounded per-session turn log. Unbounded history grows the rewriter prompt until
    latency and cost drift upward with nothing visibly breaking."""

    def __init__(self, session_id="default", max_turns=HISTORY_TURNS):
        self.session_id, self.max_turns, self.turns = session_id, max_turns, []

    def add(self, turn):
        self.turns.append(turn)
        self.turns = self.turns[-self.max_turns:]

    def transcript(self, limit=MAX_HISTORY_CHARS):
        lines = []
        for t in self.turns:
            lines.append(f"User: {t.question}")
            lines.append(f"Assistant: {t.answer[:400]}")
        text = "\n".join(lines)
        return text[-limit:]

    def clear(self):
        self.turns = []


REWRITE_PROMPT = (
    "Rewrite the user's latest message as a standalone question that makes sense with no "
    "conversation history. Resolve every pronoun and reference using the history. Do not "
    "answer it, do not add information that is not implied, and if the message is already "
    "standalone return it unchanged.\n"
    'Reply with JSON only: {"standalone": "..."}'
)


def needs_rewrite(question, conversation):
    """Cheap gate before spending a model call.

    Rewriting every turn adds a round trip to questions that plainly do not need one. A
    turn counts as dependent only if there is history and it either carries a deictic
    reference or is too short to stand alone.
    """
    if not conversation.turns:
        return False
    tokens = normalise(question).split()
    return len(tokens) <= 5 or bool(DEICTIC.intersection(tokens))


def condense(question, conversation):
    if not needs_rewrite(question, conversation):
        return question
    try:
        out, _ = prompting.chat_json(
            [{"role": "system", "content": REWRITE_PROMPT},
             {"role": "user", "content": f"History:\n{conversation.transcript()}\n\n"
                                         f"Latest message:\n{question}"}],
            model=prompting.GROQ_FAST_MODEL, max_tokens=200)
        return str(out.get("standalone", "")).strip() or question
    except Exception:
        # A rewriter failure must degrade to the raw question, never break the turn.
        return question


# --------------------------------------------------------------------------- cache
def _key(text):
    return hashlib.sha1(normalise(text).encode()).hexdigest()


class SemanticCache:
    """Question to answer store with similarity lookup, TTL and corpus versioning.

    Three rules, all load-bearing:

    1. Entries carry the corpus fingerprint. Rebuild the store and the hash changes, so
       every old entry stops matching. Without this, editing a document leaves the previous
       answer served indefinitely with nothing to explain why.
    2. Refusals are never stored. "I could not find this" describes the corpus at a moment
       in time; cache it and the answer stays missing after the document that would answer
       it is added.
    3. The similarity bar sits above the band where genuinely different questions live -
       unless the query also retrieves the same top document as the cached entry, in which
       case a lower secondary bar is enough (see CACHE_THRESHOLD_SECONDARY above).
    """

    def __init__(self, corpus_version, threshold=CACHE_THRESHOLD,
                 threshold_secondary=CACHE_THRESHOLD_SECONDARY, ttl_days=CACHE_TTL_DAYS,
                 enabled=True):
        self.corpus_version, self.threshold = corpus_version, threshold
        self.threshold_secondary = threshold_secondary
        self.ttl, self.enabled = ttl_days * 86400, enabled
        CACHE_PATH.mkdir(parents=True, exist_ok=True)
        self.col = chromadb.PersistentClient(
            path=str(CACHE_PATH), settings=Settings(anonymized_telemetry=False)
        ).get_or_create_collection(CACHE_COLLECTION, metadata={"hnsw:space": "cosine"})

    def _fresh(self, meta):
        return (meta.get("corpus_version") == self.corpus_version
                and time.time() - float(meta.get("ts", 0)) <= self.ttl)

    def _unpack(self, meta, similarity):
        try:
            srcs = json.loads(meta.get("sources", "[]"))
        except (ValueError, TypeError):
            srcs = []
        return dict(answer=meta.get("answer", ""),
                    sources=srcs,
                    similarity=round(float(similarity), 4),
                    cached_at=float(meta.get("ts", 0)))

    def lookup(self, standalone, top_doc=None):
        """top_doc is the current query's top retrieved document_id, used to let a
        paraphrase clear the lower secondary bar - see class docstring."""
        if not self.enabled or self.col.count() == 0:
            return None

        hit = self.col.get(ids=[_key(standalone)], include=["metadatas"])
        if hit["ids"]:
            meta = hit["metadatas"][0] or {}
            if self._fresh(meta):
                return self._unpack(meta, 1.0)   # exact match: no embedding, no ANN search

        qv = vectors.encode_queries([standalone])[0].tolist()
        # Look past the single nearest neighbour: a stale entry from a previous corpus
        # version can sit closer in embedding space than a fresh match just behind it, and
        # checking only n_results=1 would report a miss despite a qualifying fresh entry
        # being right there. Scan a small candidate window and take the first fresh one
        # that clears either threshold.
        res = self.col.query(query_embeddings=[qv], n_results=min(5, self.col.count()),
                             include=["metadatas", "distances"])
        if not res["ids"] or not res["ids"][0]:
            return None
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            meta = meta or {}
            if not self._fresh(meta):
                continue
            sim = 1.0 - float(dist)
            same_doc = bool(top_doc) and meta.get("top_doc") == top_doc
            if sim >= self.threshold or (sim >= self.threshold_secondary and same_doc):
                return self._unpack(meta, sim)
        return None

    def store(self, standalone, answer, sources, top_doc=None, answerable=True):
        if not self.enabled or not answerable or not answer.strip():
            return False
        top_doc = top_doc or ""
        payload = json.dumps(sources)
        if len(payload) > 8000:
            payload = json.dumps([{k: v for k, v in s.items() if k != "chunk_text"}
                                  for s in sources])
        qv = vectors.encode_queries([standalone])[0].tolist()
        self.col.upsert(ids=[_key(standalone)], documents=[standalone], embeddings=[qv],
                        metadatas=[{"answer": answer,
                                    "sources": payload,
                                    "corpus_version": self.corpus_version,
                                    "top_doc": top_doc,
                                    "ts": time.time()}])
        return True

    def invalidate(self, standalone):
        """Drop one entry - what a thumbs-down control should call."""
        self.col.delete(ids=[_key(standalone)])

    def purge_stale(self):
        got = self.col.get(include=["metadatas"])
        dead = [i for i, m in zip(got["ids"], got["metadatas"]) if not self._fresh(m or {})]
        if dead:
            self.col.delete(ids=dead)
        return len(dead)

    def stats(self):
        got = self.col.get(include=["metadatas"])
        live = sum(1 for m in got["metadatas"] if self._fresh(m or {}))
        return dict(total=len(got["ids"]), live=live, stale=len(got["ids"]) - live)
