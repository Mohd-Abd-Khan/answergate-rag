# Licensing Boundaries & Third-Party Notices

AnswerGate RAG combines custom Python source code, derived dataset artifacts, open-source pretrained models, and third-party Python packages. **Each layer is governed by its own licensing terms.**

---

## 1. Repository Source Code

- **Scope:** Core runtime modules (`01_documents.py` through `09_assistant.py`, `_bootstrap.py`, `streamlit_app.py`, `calibrate.py`, `setup.py`, `smoke_test.py`), UI assets (`assets/`, `.streamlit/config.toml`), evaluation scripts (`eval/*.py`, `eval/_evalcommon.py`), and test suite (`tests/`).
- **Current Status:** **No repository code `LICENSE` file has been assigned yet.** Pending verification of full ownership transfer documentation and third-party license compatibility, no permissive grant (such as MIT) should be assumed on the codebase.
- **Important Boundary:** Source code and synthetic evaluation utilities are separate from the Bitext dataset artifacts listed in Section 2.

---

## 2. Bitext Dataset-Derived Artifacts (`CDLA-Sharing-1.0`)

All artifacts containing raw, split, distilled, or chunked text from `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` are governed by **CDLA-Sharing-1.0** (`Copyright (c) Bitext Innovations`, source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset, agreement: https://cdla.dev/sharing-1-0/).

See [DATA_LICENSE.md](DATA_LICENSE.md) for the exact inventory of covered files (`eval/splits.jsonl`, `eval/retrieval_ground_truth_{dev,test}.jsonl`, `documents.json`, `chroma_db/`, per-query `.jsonl` logs, and error `.csv` exports) and redistribution/attribution requirements.

### Optional Minimal-Redistribution Alternative

If a downstream fork wishes to minimize redistributed dataset text in Git:
- Exclude `eval/splits.jsonl` (and optionally `eval/retrieval_ground_truth_*.jsonl` / `*_per_query.jsonl` / `*_errors.csv`) from Git tracking and regenerate `eval/splits.jsonl` locally from the original CSV using `python eval/generate_splits.py --force`.
- **Consequence of excluding `eval/splits.jsonl`:** `pytest` will skip split-dependent verification tests (`test_splits.py`, `test_corpus_build.py`, and split-overlap checks in `test_ground_truth.py`) until `eval/splits.jsonl` is regenerated locally from `data/*.csv`. Keeping `chroma_db/` and `documents.json` remains required for zero-build `streamlit run` / Streamlit Cloud startup.

---

## 3. Computational Evaluation Results & Synthetic Negatives

- **Statistical Summaries (`eval/results/*_summary.json`, `eval/results/abstention_threshold_candidates.csv`, `eval/results/corpus_build_result.json`, `eval/results/final_ground_truth_report.{md,json}`, manifests):** Quantitative outputs / statistical analytics containing no dataset passage/question text (treated as computational *Results* under CDLA-Sharing-1.0).
- **Synthetic Out-of-Scope Prompts (`eval/negatives.txt`, `eval/out_of_scope_ground_truth_dev.jsonl`, `eval/out_of_scope_ground_truth_test.jsonl`, `eval/generate_negative_ground_truth.py`):** Synthetic and curated out-of-scope evaluation questions authored outside the Bitext dataset.

---

## 4. Pretrained Models (Downloaded at Runtime, Not Committed)

| Model ID | Role | License |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | Dense passage & query embeddings (384-dim) | **MIT** |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking | **Apache-2.0** (Hugging Face model card) |

---

## 5. Runtime Python Dependencies (`requirements.txt`)

| Package | Version Audited | License |
|---|---|---|
| `torch` | `2.14.1` | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT` |
| `sentence-transformers` | `6.3.0` | `Apache-2.0` |
| `chromadb` | `1.5.9` | `Apache-2.0` |
| `rank-bm25` | `0.2.2` | `Apache-2.0` |
| `numpy` | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` |
| `pandas` | `3.1.1` | `BSD-3-Clause` |
| `openai` | `3.57.0` | `Apache-2.0` |
| `python-dotenv` | `1.2.4` | `BSD-3-Clause` |
| `streamlit` | `1.67.0` | `Apache-2.0` |
| `pysqlite3-binary` *(Linux)* | — | `zlib/libpng License` |
