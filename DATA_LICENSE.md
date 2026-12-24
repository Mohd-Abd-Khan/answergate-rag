# Data License — Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0)

## Scope

This license notice governs all **Bitext dataset-derived artifacts** distributed in this repository.  
It does **not** apply to the Python source code, tests, UI assets, or statistical summary reports (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete separation of licensing boundaries).

## Source Dataset Attribution

- **Dataset:** Bitext Customer Support LLM Chatbot Training Dataset (`Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`)
- **Data Provider / Copyright:** Copyright (c) Bitext Innovations
- **Source URL:** https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- **Pinned SHA-256 (`26,872` rows):** `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434`
- **License:** Community Data License Agreement – Sharing, Version 1.0 (**CDLA-Sharing-1.0**)
- **Full Agreement Text:** https://cdla.dev/sharing-1-0/

*(Note: The raw CSV in `data/*.csv` is excluded from Git via `.gitignore` and must be downloaded directly from Hugging Face if rebuilding the corpus or running CSV-dependent tests locally.)*

## Covered Artifacts in This Repository

The following tracked files contain original, filtered, rearranged, or distilled text from the Bitext dataset and are therefore distributed under **CDLA-Sharing-1.0** (share-alike / attribution preserved):

- `eval/splits.jsonl` — Leakage-free corpus/dev/test split assignment across all `26,872` rows (contains source question text, normalized text, intent, category, and flags).
- `eval/retrieval_ground_truth_dev.jsonl` — `540` development queries with reference answers from Bitext.
- `eval/retrieval_ground_truth_test.jsonl` — `810` test queries with reference answers from Bitext.
- `documents.json` — `27` distilled parent support documents composed of selected sentences from corpus-split Bitext responses.
- `chroma_db/` (`chroma.sqlite3` and HNSW vector segment files) — `432` indexed Bitext chunk texts and `BAAI/bge-small-en-v1.5` vector embeddings.
- `eval/results/retrieval_dev_full_per_query.jsonl`, `eval/results/retrieval_test_full_per_query.jsonl`, `eval/results/abstention_dev_per_query.jsonl`, `eval/results/answerability_test_per_query.jsonl` — Per-query evaluation logs containing question strings.
- `eval/results/retrieval_dev_full_errors.csv`, `eval/results/retrieval_test_full_errors.csv`, `eval/results/answerability_test_errors.csv` — Evaluation error exports containing question strings.

## Key CDLA-Sharing-1.0 Obligations

Downstream recipients of the covered artifacts above must comply with **CDLA-Sharing-1.0** (https://cdla.dev/sharing-1-0/):

1. **Attribution:** Retain existing attribution notices to `(c) Bitext Innovations` and the upstream dataset source link when redistributing the data or Enhanced Data.
2. **Share-Alike on Enhanced Data:** If you publish or redistribute modifications, additions, or derived data artifacts containing the covered text, those redistributed data artifacts must also be licensed under **CDLA-Sharing-1.0**, accompanied by the agreement text or a link to it.
3. **Computational Results:** Under CDLA-Sharing-1.0, *Results* obtained through Computational Use (such as aggregate benchmark metrics, model weights, or analytics that do not redistribute the dataset text) are excluded from Enhanced Data share-alike obligations.
