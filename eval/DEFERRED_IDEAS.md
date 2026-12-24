# Deferred evaluation ideas

Three ideas were designed in `grounded-rag-v2.ipynb` and never implemented. The notebook was
removed during the repository cleanup (it had never been executed — zero stored outputs — and
was superseded by the scripts in `eval/`), so the ideas are recorded here rather than lost
with the file. None of them is required by Ground Truth V1; all three are worth doing next.

The original notebook was archived in a pre-cleanup backup snapshot before removal
if the exact reference code is ever needed.

## 1. Paired bootstrap significance test

The current summaries report a 95% CI per metric, which tells you whether a single number is
stable. It does not tell you whether system A beats system B, because the two runs are scored
on the *same* queries and their errors are correlated. A paired test resamples the per-query
differences instead of the raw scores:

    d = per_query_metric(A) - per_query_metric(B)      # aligned by query_id
    boot = mean of d over 5000 resamples of d
    p = fraction of resamples where boot <= 0

Where it would go: a new `eval/compare_runs.py` taking two
`retrieval_<split>_<mode>_per_query.jsonl` files and joining on `query_id`. Everything it
needs is already saved — the per-query files exist for every run.

Why it matters: without it, "rerank beats RRF by 0.03 MRR" is an unsupported claim on 810
queries, and mode ablations cannot be reported honestly.

## 2. Staleness fixture (`INJECT_OUTDATED`)

`06_retrieve_context.py` drops chunks whose `is_current` is false and reports the count as
`stale_blocked`. Every document the builder produces has `is_current=True` and
`effective_date="2025-01-01"`, so **this guard has never fired**: `stale_blocked_count` is 0
across all 1,350 evaluated queries, which demonstrates nothing.

The notebook's fixture built a superseded variant of one document pointing back at its parent
via `parent_document_id`, so the filter had something real to remove.

Where it would go: an opt-in flag on `01_documents.py` (e.g. `--inject-outdated`) writing a
variant document, plus an assertion in the retrieval evaluator that the stale chunk never
reaches `sources`. Keep it off by default — it changes the corpus fingerprint.

Why it matters: an untested guard in the context builder is indistinguishable from a guard
that does not work.

## 3. Title-indexing leakage ablation

`03_chunking.py` deliberately indexes `section + chunk` and **not** the document title,
because here the title is the intent name — the label being predicted. The comment in that
file asserts indexing it "inflates every score"; the size of that inflation has never been
measured on this corpus.

The ablation: rebuild the index with `title + category + chunk` as `search_text`, re-run
`eval/evaluate_retrieval.py --split dev --mode full`, and report both numbers. The honest
figure for a client stays the one without titles — on their corpus, titles are not answer
keys — but the gap quantifies how much of a naive benchmark is an artefact.

Run it on **dev only**. It requires a second index build, so use a separate `CHROMA_PATH` and
do not overwrite the committed store.
