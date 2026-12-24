"""Chunking.

Three changes from the lab's `chunk_text(chunk_size=60, overlap=15)`:

**Tokens, not words.** A 60-word window is an unknown number of tokens to the encoder, so
some chunks silently overflow its window while others waste it.

**Sentence-aligned, never crossing a section.** A fixed word stride cuts mid-instruction,
which is visible in the lab's output. Packing whole sentences keeps every chunk coherent.

**No document title in the indexed text.** The lab used
`search_text = preprocess(title + chunk)`. Here the title is the intent name - the label a
retrieval benchmark would be scoring against - so indexing it inflates every score in a way
that will not reproduce on a client's documents, where titles are not answer keys. The
section header goes in instead: it is a genuine topical signal that survives the move to
another corpus.
"""
CHUNK_TOKENS = 180
OVERLAP_SENTS = 1


def pack_sentences(sentences, tokenizer, max_tokens=CHUNK_TOKENS, overlap=OVERLAP_SENTS):
    chunks, cur, cur_n = [], [], 0
    for s in sentences:
        n = len(tokenizer.encode(s, add_special_tokens=False))
        if cur and cur_n + n > max_tokens:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
            cur_n = sum(len(tokenizer.encode(x, add_special_tokens=False)) for x in cur)
        cur.append(s)
        cur_n += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(documents, tokenizer):
    rows = []
    for doc in documents:
        for section, sents in doc["sections"].items():
            for i, piece in enumerate(pack_sentences(sents, tokenizer)):
                rows.append({
                    "chunk_id": f"d{doc['document_id']}_{section.lower()}_{i}",
                    "document_id": doc["document_id"],
                    "parent_document_id": doc["parent_document_id"],
                    # Carried in metadata only, never in search_text - see the note above on
                    # why the intent label must not be indexed. Having it on the retrieved
                    # row lets evaluation and error analysis read the label off a result
                    # instead of joining back through documents.json.
                    "intent": doc["intent"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "section": section,
                    "effective_date": doc["effective_date"],
                    "is_current": str(doc["is_current"]),
                    "chunk_text": piece,
                    "search_text": f"{section} {piece}",
                })
    return rows
