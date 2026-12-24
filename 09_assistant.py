"""The single entry point the Streamlit app calls.

Order matters and is the whole point of this module:

    raw turn -> condense with history -> retrieve once -> cache lookup -> gate -> generate -> cache store

The rewrite happens before retrieval so a follow-up has a subject to search for, and before
the cache lookup so the key is always a standalone question. Retrieval happens exactly once:
the cache lookup needs the top retrieved document (a paraphrase that lands on the same
document can hit the cache below the plain similarity bar - see 08_memory.py), and a miss
reuses the same retrieval package for generation instead of searching again.
"""
import collections
import time
from importlib import import_module

vectors = import_module("04_vector_representation")
context_mod = import_module("06_retrieve_context")
prompting = import_module("07_prompting")
memory = import_module("08_memory")

REFUSAL = ("I could not find this in the available documentation. "
           "Please rephrase, or I can pass this to a human agent.")
MAX_SESSIONS = 500


class Assistant:
    def __init__(self, index=None, cache_enabled=True):
        self.index = index or vectors.Index()
        if len(self.index) == 0:
            raise RuntimeError(
                "The vector store is empty. Run: python 05_create_chroma_store.py --reset")
        self.cache = memory.SemanticCache(self.index.version, enabled=cache_enabled)
        self.sessions = collections.OrderedDict()

    def session(self, session_id="default"):
        if session_id in self.sessions:
            self.sessions.move_to_end(session_id)
            return self.sessions[session_id]
        if len(self.sessions) >= MAX_SESSIONS:
            self.sessions.popitem(last=False)
        convo = memory.Conversation(session_id)
        self.sessions[session_id] = convo
        return convo

    def ask(self, question, session_id="default", use_cache=True):
        t0 = time.perf_counter()
        convo = self.session(session_id)
        standalone = memory.condense(question, convo)
        pkg = context_mod.build_context(self.index, standalone)
        top_doc = pkg["sources"][0]["document_id"] if pkg["sources"] else None

        if use_cache:
            hit = self.cache.lookup(standalone, top_doc=top_doc)
            if hit:
                convo.add(memory.Turn(question=question, answer=hit["answer"],
                                      standalone=standalone, sources=hit["sources"]))
                return dict(question=question, standalone=standalone, answered=True,
                            answer=hit["answer"], sources=hit["sources"],
                            confidence="cached", cached=True,
                            cache_similarity=hit["similarity"],
                            retrieval_score=round(pkg["top_score"], 3),
                            stale_blocked=pkg["stale_blocked"], gated=False,
                            latency_ms=round(1000 * (time.perf_counter() - t0), 1))

        res = prompting.answer_question(self.index, standalone, pkg=pkg)
        answered = bool(res["answerable"] and res["answer"])
        answer = res["answer"] if answered else REFUSAL

        sources = []
        if answered:
            sources = [dict(id=s["source_id"], title=s["title"], section=s["section"],
                            date=s["effective_date"], score=s["score"],
                            chunk_text=s["chunk_text"])
                       for s in pkg["sources"]
                       if not res["source_ids"] or s["source_id"] in res["source_ids"]]
            self.cache.store(standalone, answer, sources, top_doc=top_doc, answerable=True)

        convo.add(memory.Turn(question=question, answer=answer, standalone=standalone,
                              sources=sources))
        return dict(question=question, standalone=standalone, answered=answered,
                    answer=answer, sources=sources, confidence=res["confidence"],
                    cached=False, cache_similarity=None,
                    retrieval_score=round(pkg["top_score"], 3),
                    bad_citations=res.get("bad_citations", []),
                    stale_blocked=pkg["stale_blocked"], gated=res["gated"],
                    latency_ms=round(1000 * (time.perf_counter() - t0), 1))

    def forget_answer(self, standalone):
        self.cache.invalidate(standalone)

    def reset_session(self, session_id="default"):
        self.session(session_id).clear()
