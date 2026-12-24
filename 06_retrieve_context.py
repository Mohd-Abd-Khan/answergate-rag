"""Context assembly.

Two corrections to the lab's `build_context(k=4, max_sources=3)`:

**It forced three different documents into every prompt.** With `seen_documents` blocking a
second chunk from the same document and `max_sources=3`, a question whose answer lives in
one document still got two unrelated ones attached. That is not extra coverage - it burns
the token budget and hands the model plausible wrong material to quote. Selection here is
driven by a score floor relative to the best chunk, so a confident single document is
served alone, and up to two chunks from the same document are allowed because two sections
of the right document beat one section of the wrong one.

**It sorted outdated sources lower instead of removing them.** The prompt in 07 tells the
model never to use a superseded source while the context builder kept handing it one - the
rule and the data contradicted each other. Superseded chunks are dropped outright, and the
count of blocks is returned so the app can show that the guard fired.
"""
from importlib import import_module

vectors = import_module("04_vector_representation")

MIN_SCORE_RATIO = 0.55
MAX_SOURCES = 4
MAX_PER_DOC = 2
CONTEXT_TOKENS = 900


def build_context(index, question, k=None):
    k = k or vectors.TOP_K
    docs = vectors.hybrid_search(index, question, k=k)
    if not docs:
        return dict(query=question, sources=[], context_text="", top_score=0.0,
                    used_tokens=0, stale_blocked=0)

    winners = {d["document_id"] for d in docs[:MAX_SOURCES]}
    seen = {d["chunk_id"] for d in docs}
    extra = [c["chunk_id"] for c in index.chunks
             if c.get("parent_document_id", c["document_id"]) in winners
             and c["chunk_id"] not in seen][:40]

    pairs = [(d["chunk_id"], d["score"]) for d in docs]
    if extra:
        pairs += vectors.rerank(index, question, extra)
    pairs.sort(key=lambda t: (-t[1], t[0]))

    current = [(c, s) for c, s in pairs if index.by_id[c]["is_current"]]
    stale = len(pairs) - len(current)
    if not current:
        return dict(query=question, sources=[], context_text="", top_score=0.0,
                    used_tokens=0, stale_blocked=stale)
    pairs = current

    tokenizer = vectors.get_embedder().tokenizer
    floor = pairs[0][1] * MIN_SCORE_RATIO
    chosen, per_doc, used = [], {}, 0

    for cid, score in pairs:
        if score < floor or len(chosen) >= MAX_SOURCES:
            continue
        row = index.by_id[cid]
        did = row.get("parent_document_id", row["document_id"])
        if per_doc.get(did, 0) >= MAX_PER_DOC:
            continue
        n = len(tokenizer.encode(row["chunk_text"], add_special_tokens=False))
        if chosen and used + n > CONTEXT_TOKENS:
            continue
        chosen.append(dict(source_id=len(chosen) + 1, document_id=did, chunk_id=cid,
                           title=row.get("title", ""), section=row.get("section", ""),
                           effective_date=row.get("effective_date", ""),
                           score=round(score, 4), chunk_text=row["chunk_text"]))
        per_doc[did] = per_doc.get(did, 0) + 1
        used += n

    context = "\n\n".join(
        f"[Source {c['source_id']}] {c['title']} > {c['section']} | {c['effective_date']}\n"
        f"{c['chunk_text']}" for c in chosen)

    return dict(query=question, sources=chosen, context_text=context,
                top_score=float(pairs[0][1]), used_tokens=used, stale_blocked=stale)
