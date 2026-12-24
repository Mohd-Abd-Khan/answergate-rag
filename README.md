# AnswerGate RAG

### Evidence-grounded customer support powered by Hybrid RAG

AnswerGate RAG is a professional customer-support assistant that answers questions using an indexed knowledge base instead of relying on unsupported model knowledge.

The system combines dense retrieval, BM25 lexical search, Reciprocal Rank Fusion, Cross-Encoder reranking, conversation memory, semantic caching, source citations, and calibrated answer abstention in one reproducible RAG pipeline.

The project includes a polished Streamlit interface, a leakage-free Ground Truth benchmark, automated evaluation tools, and a deployment-ready Chroma vector store.

Maintained by [Mohd-Abd-Khan](https://github.com/Mohd-Abd-Khan).

### Engineering Improvements
- **Calibrated Gate Safety**: Replaced the uncalibrated `0.30` fallback in `07_prompting.py` with the dev-calibrated threshold (`0.7825` after Fix 6/Fix 8, up from `0.6260`) and Streamlit Cloud secrets support.
- **Hard Out-of-Scope Evaluation & Account Rule (Fix 6)**: Added 60 hard look-alike out-of-scope questions (`30` dev / `30` test across `near_domain_uncovered` and `unsupported_capability`) plus `SYSTEM_PROMPT` Rule 5 for live/account-data queries, raising the calibrated gate to `0.7825`.
- **Metadata & Model Corpus Versioning (Fix 8)**: Updated `corpus_version()` in `05_create_chroma_store.py` to hash `EMBED_MODEL`, chunk IDs, chunk text, and chunk metadata, invalidating stale cache entries automatically when metadata or models change.
- **Cache Resilience (Fix 2)**: Hardened the semantic answer cache against cut-off or malformed JSON payloads in metadata, backed by a regression unit test.
- **Precise Rate-Limit Handling (Fix 3)**: Switched from loose substring matching to strict `RateLimitError` detection with exponential backoff.
- **Look-Alike Cache Verification (Fix 4)**: Verified 6 look-alike query pairs (`max cosine sim = 0.8595 < 0.88`), confirming zero false cache hits at `CACHE_THRESHOLD_SECONDARY=0.88`.
- **Stale Context Pre-Filtering (Fix 5)**: Filtered non-current chunks prior to computing gate `top_score` in `06_retrieve_context.py`.
- **Dynamic Model Fallback & UI Polish**: Added auto-discovery fallback for Groq chat models (preventing 404 crashes) and cleaned up Streamlit error handling so spinners never hang on API errors.
- **Memory & Store Hygiene (Fix 7)**: Added bounded LRU chat session caching (`MAX_SESSIONS=500` in `09_assistant.py`) and orphan chunk cleanup on vector store upserts (`05_create_chroma_store.py`).

---

## Highlights

- Hybrid retrieval using dense embeddings and BM25.
- Reciprocal Rank Fusion for candidate aggregation.
- Cross-Encoder reranking for accurate final ranking.
- Parent-document collapse to reduce duplicate results.
- Evidence-grounded answers with visible source passages.
- Calibrated refusal for unsupported questions.
- Conversation memory for follow-up questions.
- Semantic answer cache with corpus-version validation.
- Leakage-free Corpus, Development, and Test splits.
- Reproducible retrieval and answerability evaluation.
- Professional Streamlit interface.
- Streamlit Cloud-ready configuration.
- No external LLM calls during offline evaluation.

---

## User Interface

The Streamlit application provides:

- A professional responsive chat interface.
- Suggested starter questions.
- Live knowledge-base status.
- Indexed topic and category information.
- Conversation reset controls.
- Optional semantic answer caching.
- Grounded-answer and refusal states.
- Source evidence expanders.
- Retrieval, latency, confidence, and cache diagnostics.
- Safe error handling without exposing secrets or local paths.

Example questions:

- How can I cancel my order?
- What payment methods are accepted?
- How long does a refund take?
- How can I track my order?
- How do I update my shipping address?
- Where can I find my invoice?

---

## Application Screenshots

### Application Interface
Overview of AnswerGate RAG and its knowledge base.

![Application Interface](assets/screenshots/homepage.png)

### Grounded Answer Generation
Generated response with retrieval diagnostics and source transparency.

![Grounded Answer Generation](assets/screenshots/answer-generation.png)

### Intelligent Abstention
Refuses unsupported questions when documentation does not provide sufficient evidence.

![Intelligent Abstention](assets/screenshots/refusal-gate.png)

---

## System Architecture

```mermaid
flowchart TD
    A[Raw Bitext Dataset] --> B[Leakage-Free Split]
    B --> C[Corpus]
    B --> D[Development Set]
    B --> E[Final Test Set]

    C --> F[Document Distillation]
    F --> G[Section-Aware Chunking]
    G --> H[Dense Embeddings]
    H --> I[(Chroma Vector Store)]

    Q[User Question] --> M[Conversation Memory]
    M --> R[Standalone Query]

    R --> DR[Dense Retrieval]
    R --> BM[BM25 Retrieval]

    DR --> RF[Reciprocal Rank Fusion]
    BM --> RF

    RF --> CE[Cross-Encoder Reranking]
    CE --> DC[Document Collapse]
    DC --> CB[Context Building]

    CB --> CA[Semantic Cache Lookup]
    CA -->|Cache Hit| ANS[Grounded Answer]
    CA -->|Cache Miss| AG[Abstention Gate]

    AG -->|Supported| LLM[Groq LLM Generation]
    AG -->|Unsupported| REF[Safe Refusal]

    LLM --> CV[Citation Validation]
    CV --> ANS
    ANS --> UI[Streamlit Interface]
    REF --> UI
```

---

## Retrieval Pipeline

The retrieval process runs in multiple stages:

1. **Question preprocessing**  
   The user question is normalized for lexical search while preserving a natural version for semantic retrieval.

2. **Conversation-aware rewriting**  
   Follow-up questions are converted into standalone questions using recent conversation context.

3. **Dense retrieval**  
   The query is embedded using:

   ```text
   BAAI/bge-small-en-v1.5
   ```

4. **BM25 retrieval**  
   Lexical matching retrieves documents containing important query terms.

5. **Reciprocal Rank Fusion**  
   Dense and BM25 rankings are merged without directly mixing incompatible score scales.

6. **Cross-Encoder reranking**  
   Candidate query–chunk pairs are reranked using:

   ```text
   cross-encoder/ms-marco-MiniLM-L-6-v2
   ```

7. **Document collapse**  
   Multiple chunks from the same parent document are collapsed into one document-level result.

8. **Context building**  
   Relevant chunks are selected using score, token-budget, document-diversity, and freshness constraints.

9. **Abstention gate**  
   Questions below the calibrated support threshold are refused before generation.

10. **Grounded generation**  
    The language model receives only the selected numbered sources and must cite them in its answer.

---

## Current Knowledge Base

The current leakage-free knowledge base contains:

| Property | Value |
|---|---:|
| Parent documents | 27 |
| Indexed chunks | 432 |
| Categories | 11 |
| Embedding dimensions | 384 |
| Corpus version | `815b00f52729de7b` |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

The application reads these values dynamically from the active index. They are not hard-coded in the interface.

---

## Leakage-Free Ground Truth

The original dataset contains:

| Property | Value |
|---|---:|
| Raw rows | 26,872 |
| Unique intents | 27 |
| Unique normalized question groups | 24,073 |

The split unit is:

```text
(intent, normalized_question)
```

This prevents duplicate versions of the same question from appearing in multiple splits.

### Split design

| Split | Unique query groups | Raw rows | Purpose |
|---|---:|---:|---|
| Corpus | 22,723 | 25,314 | Build the indexed knowledge base |
| Development | 540 | 620 | Calibrate thresholds and configurations |
| Test | 810 | 938 | Final untouched evaluation |

Leakage checks confirmed:

```text
Development rows entering corpus:        0
Test rows entering corpus:               0
Development rows sampled for documents:  0
Test rows sampled for documents:         0
```

The Ground Truth is defined at the **parent-document level**:

```text
question → expected intent → expected document ID
```

Chunk-level and section-level Ground Truth are intentionally not claimed because they would require manual annotation.

---

## Results & Evaluation

All automated evaluations run offline against the leakage-free parent-document benchmark (`corpus_version = 815b00f52729de7b`, `432` indexed chunks across `27` documents) with **`semantic_cache_used = false`** and **`external_llm_called = false`**. Threshold selection uses the **dev** split only (`ABSTAIN_FLOOR = 0.7825`); the **test** split is evaluated once with that frozen threshold.

The metrics below are separated strictly by subsystem: **Information Retrieval**, **Binary Classification (Abstention Gate)**, and **End-to-End RAG Status**.

---

### 1. Information Retrieval Performance

- **Components Evaluated:** `04_vector_representation.hybrid_search()` + `06_retrieve_context.build_context()`
- **Configuration:** Embeddings `BAAI/bge-small-en-v1.5` (`384`-dim) + BM25 + RRF (`candidate_k=60`) -> Cross-Encoder Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` (`rerank_pool=40`, `top_k=5`); Context Builder (`context_tokens=900`, `max_sources=4`, `max_per_doc=2`, `min_score_ratio=0.55`, `mode="full"`)
- **Dataset / Splits:** Bitext Leakage-Free Ground Truth — **Dev (`540` queries)** and **Test (`810` queries)** (parent-document level; `2,000`-resample bootstrap 95% CIs, `seed=13`)
- **Sources:** `eval/results/retrieval_dev_full_summary.json`, `eval/results/retrieval_test_full_summary.json`

#### Official Strict Document-Level Metrics

| Metric | Dev (`n = 540`) | Test (`n = 810`) | Test 95% CI |
|---|---:|---:|---|
| Hit Rate@1 | 92.41% | **92.59%** | [0.9074, 0.9432] |
| Hit Rate@3 | 99.26% | **99.14%** | [0.9840, 0.9975] |
| Hit Rate@5 (Recall@5) | 100.00% | **100.00%** | [1.0000, 1.0000] |
| Mean Reciprocal Rank (MRR) | 95.99% | **95.92%** | [0.9489, 0.9686] |
| Category Accuracy@1 | 99.07% | **99.26%** | — |
| Document Context Recall | 97.78% | **97.90%** | [0.9691, 0.9877] |
| Document Context Precision | 70.94% | **70.70%** | — |
| Mean Sources in Context | 2.63 | **2.66** | — |
| Mean Context Tokens | 427.77 | **433.83** | — |
| No-Context Rate / Stale Blocked | 0.00% / 0 | **0.00% / 0** | — |

#### Lenient Diagnostic Retrieval Metrics (Same-Category Sibling Counted Relevant)

| Metric | Dev (`n = 540`) | Test (`n = 810`) |
|---|---:|---:|
| Lenient Hit@1 | 99.07% | 99.26% |
| Lenient Hit@3 | 100.00% | 99.88% |
| Lenient Hit@5 | 100.00% | 100.00% |
| Lenient MRR | 99.54% | 99.60% |

*Unavailable retrieval metrics:* Chunk-level and section-level Precision/Recall/MRR are **not computed** because Ground Truth V1 provides parent-document annotations only (`chunk_level_metrics: "not computed"`). Lenient numbers are diagnostic only; strict parent-document metrics remain the official benchmark.

---

### 2. Binary Classification Performance (Abstention / Answerability Gate)

- **Component Evaluated:** Pre-generation answerability decision rule `06_retrieve_context.build_context(index, question)["top_score"] >= ABSTAIN_FLOOR`
- **Scoring Model & Threshold:** `cross-encoder/ms-marco-MiniLM-L-6-v2` sigmoid probability score; **`ABSTAIN_FLOOR = 0.7825`** (selected on Dev over `320` threshold candidates maximizing balanced accuracy, then frozen with `threshold_tuned_here = false`)
- **Dataset / Splits:**
  - **Dev (`n = 620`):** `540` answerable + `80` out-of-scope queries
  - **Test (`n = 940`):** `810` answerable + `130` out-of-scope queries (`100` V1 negatives + `30` hard look-alike negatives)
- **Sources:** `eval/results/abstention_dev_summary.json`, `eval/results/answerability_test_summary.json`

| Metric | Dev Calibration (`n = 620`) | Test Evaluation (`n = 940`) | Test 95% CI |
|---|---:|---:|---|
| Accuracy | 87.10% | **87.77%** | [0.8553, 0.8990] |
| Balanced Accuracy | 87.27% | **86.44%** | — |
| Precision (Positive = Answerable) | 97.92% | **97.28%** | — |
| Recall (Sensitivity / TPR) | 87.04% | **88.27%** | [0.8605, 0.9049] |
| F1-score | 92.16% | **92.56%** | — |
| Specificity (TNR) | 87.50% | **84.62%** | [0.7846, 0.9000] |
| False Answer Rate (FPR) | 12.50% | **15.38%** | — |
| False Refusal Rate (FNR) | 12.96% | **11.73%** | — |
| Confusion Matrix (`TP / FP / TN / FN`) | `470 / 10 / 70 / 70` | **`715 / 20 / 110 / 95`** | — |

#### Test Out-of-Scope Refusal Breakdown by Category (`n = 130`, `eval/results/answerability_test_summary.json`)

| Out-of-Scope Category | Refused / Total | Refusal Rate | Median Cross-Encoder Score |
|---|---:|---:|---:|
| `off_domain` | 25 / 25 | **100.00%** | 0.0000 |
| `near_domain_uncovered` | 37 / 40 | **92.50%** | 0.0040 |
| `unsafe_or_policy` | 21 / 25 | **84.00%** | 0.0034 |
| `unsupported_capability` | 27 / 40 | **67.50%** | 0.0486 |

*Score separation (Test):* Answerable `median = 0.9963` (`p10 = 0.6989`) vs. Out-of-Scope `median = 0.0022` (`p90 = 0.9104`).  
*Unavailable classification metrics:* **ROC-AUC** and **PR-AUC** are **not computed or stored** in the evaluation pipeline outputs.

---

### 3. End-to-End RAG & Verification Status

- **End-to-End Generation Metrics (Answer Correctness, Faithfulness, Citation Accuracy):** **Not evaluated in automated benchmarks.** `final_ground_truth_report.json` explicitly disables Groq LLM calls during evaluation (`external_llm_called = false`), and human-graded answer correctness/claim-entailment benchmarking has not yet been run.
- **Measured Offline & Protocol Verification (`smoke_test.py --offline`, `pytest`):**
  - Offline end-to-end retrieval & gate smoke check (`smoke_test.py --offline`, Groq disabled): **9/9 checks passed** against corpus `815b00f52729de7b` (`ABSTAIN_FLOOR = 0.7825`; `Q1` Cancel Order score `0.9999`, `Q3` Get Refund score `0.9987`, `Q4` off-domain query gated at `0.0000` with `0` sources forwarded).
  - Test suite (`pytest -q`): **75/75 passed** with Bitext CSV present (**71/75 passed** CSV-independent subset on clean clone), verifying zero train/dev/test leakage (`0` dev or test rows in corpus).

---

### 4. Baseline vs. Final Run Comparison & Key Takeaways

| Metric | Baseline Run (`d4e8e694dafb7088`) | Final Run (`815b00f52729de7b`) |
|---|---:|---:|
| Code default `ABSTAIN_FLOOR` (before Fix 1) | `0.30` (fallback) | `0.7825` (matches dev calibration) |
| Calibrated `ABSTAIN_FLOOR` (dev) | `0.6260` | `0.7825` |
| Dev / Test out-of-scope negatives | `50` / `100` | `80` / `130` (+60 hard look-alikes) |
| Test Retrieval Hit@1 / Hit@5 / MRR | `92.59%` / `100.00%` / `95.92%` | `92.59%` / `100.00%` / `95.92%` |
| Test Document Context Precision | `70.68%` | `70.70%` |
| Test Answerability Accuracy | `90.22%` (`100` neg) | `87.77%` (`130` neg w/ 30 hard OOS) |
| Test Balanced Accuracy | `87.93%` | `86.44%` |
| Test Precision / Recall / F1 | `98.00%` / `90.86%` / `94.30%` | `97.28%` / `88.27%` / `92.56%` |
| Test False Answer Rate / False Refusal Rate | `15.00%` / `9.14%` | `15.38%` / `11.73%` |
| Offline smoke checks / Test suite | `9/9`, `73` passed | `9/9`, `75` passed |

**What the results demonstrate:**
- **High document retrieval reliability:** Hybrid dense + BM25 + cross-encoder reranking retrieves the exact target document in the top 5 (`100.00%` Hit@5 / Recall@5, `95.92%` MRR) on `810` held-out test queries, with most Hit@1 misses (`92.59%` strict vs. `99.26%` lenient) selecting a closely related sibling document within the right category (`99.26%` Category@1).
- **Strong off-domain & near-domain gate precision, clear capability boundary:** At `ABSTAIN_FLOOR = 0.7825`, classification achieves **97.28%** precision and **100.00%** refusal on `off_domain` queries (`92.50%` on `near_domain_uncovered`), even after adding `60` hard look-alike negatives. However, the **67.50%** refusal rate on `unsupported_capability` queries highlights why a static relevance threshold cannot replace an explicit capability/account-access policy layer (paired with `SYSTEM_PROMPT` Rule 5 at generation time).

---

## Project Structure

```text
answergate-rag/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── styles.css
│   └── answergate_logo.svg
│
├── data/
│   └── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
│
├── eval/
│   ├── _evalcommon.py
│   ├── generate_splits.py
│   ├── export_ground_truth.py
│   ├── generate_negative_ground_truth.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_answerability.py
│   ├── run_ground_truth_pipeline.py
│   ├── splits.jsonl
│   ├── split_manifest.json
│   ├── corpus_build_manifest.json
│   ├── ground_truth_manifest.json
│   ├── retrieval_ground_truth_dev.jsonl
│   ├── retrieval_ground_truth_test.jsonl
│   ├── out_of_scope_ground_truth_dev.jsonl
│   ├── out_of_scope_ground_truth_test.jsonl
│   ├── negative_ground_truth_manifest.json
│   ├── DEFERRED_IDEAS.md
│   └── results/
│
├── tests/
│   ├── conftest.py
│   ├── test_splits.py
│   ├── test_corpus_build.py
│   ├── test_ground_truth.py
│   ├── test_negatives.py
│   ├── test_pipeline_guards.py
│   └── test_streamlit_ui.py
│
├── chroma_db/
├── documents.json
│
├── 01_documents.py
├── 02_preprocessing.py
├── 03_chunking.py
├── 04_vector_representation.py
├── 05_create_chroma_store.py
├── 06_retrieve_context.py
├── 07_prompting.py
├── 08_memory.py
├── 09_assistant.py
│
├── _bootstrap.py
├── calibrate.py
├── setup.py
├── smoke_test.py
├── streamlit_app.py
│
├── .env.example
├── .gitignore
├── DATA_LICENSE.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
└── README.md
```

---

## Main Files

| File | Responsibility |
|---|---|
| `01_documents.py` | Builds distilled parent documents from corpus-only responses |
| `02_preprocessing.py` | Provides natural-text and normalized-text preprocessing |
| `03_chunking.py` | Creates section-aware, sentence-aligned chunks |
| `04_vector_representation.py` | Implements dense, BM25, RRF, and Cross-Encoder retrieval |
| `05_create_chroma_store.py` | Builds the persistent Chroma vector store |
| `06_retrieve_context.py` | Selects and formats grounded context |
| `07_prompting.py` | Handles abstention, LLM generation, and citation validation |
| `08_memory.py` | Provides conversation memory and semantic caching |
| `09_assistant.py` | Orchestrates the complete runtime pipeline |
| `streamlit_app.py` | Professional Streamlit user interface |
| `calibrate.py` | Calibrates the answerability threshold using Development data |
| `eval/` | Ground Truth creation and reproducible evaluation |
| `tests/` | Leakage, retrieval, protocol, and interface validation |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Mohd-Abd-Khan/answergate-rag.git
cd answergate-rag
```

### 2. Create a virtual environment

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

#### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the API key

Copy the example environment file:

#### Windows

```powershell
Copy-Item .env.example .env
```

#### Linux or macOS

```bash
cp .env.example .env
```

Set your Groq API key inside `.env`:

```env
GROQ_API_KEY=your_groq_api_key
ABSTAIN_FLOOR=0.7825
```

Never commit `.env`.

---

## Dataset Acquisition (Optional for Running App, Required for Rebuilds & Full Suite)

AnswerGate RAG includes the prebuilt leakage-free Chroma vector store (`chroma_db/`), distilled documents (`documents.json`), and evaluation manifests so the Streamlit application and offline smoke test run immediately after cloning.

The raw source CSV (`19.2 MB`) is excluded from Git via `.gitignore`. To run the full `75`-test suite or rebuild splits and the vector store from scratch:

1. Download **`Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`** from Hugging Face:
   - Source: [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
2. Place the file at:

   ```text
   data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
   ```

3. Verify integrity (`SHA-256`):

   ```text
   6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434
   ```

Quick download example (inside your activated `.venv` after `pip install huggingface_hub`):

```python
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

src = hf_hub_download(
    repo_id="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    filename="Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
    repo_type="dataset",
)
Path("data").mkdir(exist_ok=True)
shutil.copy(src, "data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
```

All Bitext-derived data artifacts are attributed to **Bitext Innovations** and redistributed under **CDLA-Sharing-1.0** — see [DATA_LICENSE.md](DATA_LICENSE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Run the Application

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

The live application requires a valid Groq API key (`GROQ_API_KEY` in `.env`) for answer generation. It runs immediately using the committed `chroma_db/` store without downloading the raw Bitext CSV.

Retrieval, Ground Truth evaluation, threshold calibration, and offline smoke testing do not require an external LLM call.

---

## Run Offline Validation & Tests

### 1. Offline Smoke Test (Clean Clone — No CSV or Groq API Key Needed)

```bash
python smoke_test.py --offline
```

Expected result:

```text
ALL OFFLINE CHECKS PASSED (9/9 checks)
```

### 2. Clean-Clone Tests Without Downloading the Raw CSV (`71 tests`)

Without `data/*.csv`, `71` retrieval, ground-truth, negative, protocol-guard, cache, and UI tests pass out of the box (deselecting the `4` tests that read the raw Bitext CSV directly):

```bash
python -m pytest -q -k "not test_split_is_deterministic and not test_corpus_builder_excludes_dev_and_test and not test_sampled_build_rows_are_corpus_only and not test_build_documents_records_provenance"
```

### 3. Complete Test Suite (`75 tests` — Requires Bitext CSV in `data/`)

Once `data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` is present, run the full suite:

```bash
python -m pytest -q
```

Expected result:

```text
75 passed
```

---

## Rebuild the Knowledge Base

The repository includes the current Chroma store for deployment.

A rebuild is only required when the raw dataset, document-building logic, chunking logic, embedding model, or split definition changes.

Ensure the source CSV exists under `data/`, then run:

```bash
python eval/generate_splits.py
python 05_create_chroma_store.py --reset
python eval/export_ground_truth.py
python eval/generate_negative_ground_truth.py --force
python calibrate.py
```

The build fails safely if:

- the split file is missing;
- the dataset hash does not match;
- Development or Test rows enter the corpus;
- a sampled document row is not assigned to the Corpus split;
- the Ground Truth does not map to the rebuilt documents.

---

## Run the Complete Evaluation Pipeline

```bash
python eval/run_ground_truth_pipeline.py --all
```

The orchestrator performs the workflow in the required order:

1. Validate or generate the splits.
2. Build or validate the corpus.
3. Export the Ground Truth.
4. Generate the negative Ground Truth.
5. Run tests.
6. Calibrate using Development data.
7. Evaluate Development retrieval.
8. Evaluate final Test retrieval.
9. Evaluate final Test answerability.
10. Generate the final reports.

Important outputs are saved under:

```text
eval/results/
```

Including:

```text
abstention_dev_summary.json
retrieval_test_full_summary.json
retrieval_test_full_errors.csv
retrieval_test_full_per_query.jsonl
answerability_test_summary.json
answerability_test_errors.csv
answerability_test_per_query.jsonl
final_ground_truth_report.md
final_ground_truth_report.json
```

---

## Streamlit Cloud Deployment

### Required repository files

The deployed repository must contain:

- `streamlit_app.py`
- `_bootstrap.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `assets/`
- `documents.json`
- the complete active `chroma_db/`
- all runtime modules from `01_documents.py` through `09_assistant.py`

The raw dataset is not required for normal application startup when the current vector store is included.

### Deployment steps

1. Push the repository to GitHub.
2. Open Streamlit Community Cloud.
3. Select the GitHub repository.
4. Set the main file path to:

   ```text
   streamlit_app.py
   ```

5. Add the following secrets in Streamlit Cloud:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ABSTAIN_FLOOR = "0.7825"
   ```

6. Deploy the application.

Do not upload `.env` or include API keys in GitHub.

---

## Semantic Cache

AnswerGate RAG stores reusable answers in a local semantic cache.

A cached answer is returned only when:

- the new question is sufficiently similar;
- the relevant top document is compatible;
- the cache entry belongs to the active corpus version;
- the cache entry has not expired.

Changing the knowledge base changes the corpus fingerprint, which automatically invalidates older cache entries.

The cache is local and regenerable:

```text
cache_db/
```

It should not be committed to Git.

---

## Grounding and Citation Rules

The generation layer is instructed to:

- answer only from the numbered context sources;
- avoid unsupported claims;
- cite the source IDs it uses;
- return an unanswerable result when evidence is insufficient;
- avoid inventing controls, policies, requirements, or procedures.

Citation validation confirms that returned source IDs exist in the supplied context.

This is not equivalent to full claim-level entailment verification. Human review or a dedicated faithfulness evaluator is still required for certified answer-quality evaluation.

---

## Known Limitations

- Out-of-scope questions are auto-curated and not yet human-reviewed.
- Chunk-level Ground Truth is not implemented.
- Section-level Ground Truth is not implemented.
- Final answer correctness has not been human-certified.
- Faithfulness and citation correctness are not yet evaluated claim by claim.
- A retrieval threshold cannot independently enforce authorization, privacy, or live-data capability policies.
- Similar intents may retrieve a correct-category sibling document before the strict expected document.
- Reference answers should not be evaluated primarily with Exact Match, BLEU, or ROUGE.

---

## Recommended Next Improvements

1. Human-review the unsafe and unsupported-capability negative questions.
2. Add a capability and policy gate for unauthorized or live-data requests.
3. Evaluate generation correctness and faithfulness on a reviewed sample.
4. Add manually annotated chunk-level relevance for a focused subset.
5. Test the stale-document guard using a controlled outdated-document fixture.
6. Compare retrieval configurations using paired statistical significance tests.

---

## Reproducibility

Every evaluation artifact records or validates:

- source dataset hash;
- split manifest hash;
- corpus version;
- retrieval configuration;
- embedding and reranking models;
- evaluation timestamp;
- per-query outputs;
- aggregate metrics;
- threshold-selection results.

The final Test set is evaluated only after the Development threshold has been selected and frozen.

Semantic cache and external LLM generation are disabled during retrieval and answerability evaluation.

---

## Technology Stack

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- BGE embeddings
- BM25
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Groq API
- Pandas
- NumPy
- scikit-learn
- Pytest

---

## Project Status

```text
Ground Truth V1:          Complete
Leakage-free corpus:      Complete
Document retrieval:       Evaluated
Answerability gate:       Evaluated
Professional UI:          Complete
Streamlit Cloud support:  Ready
Chunk-level annotation:   Not implemented
Human answer evaluation:  Not implemented
```

---

## Licensing & Attribution

Code, dataset-derived artifacts, pretrained models, and dependencies are governed separately — see [DATA_LICENSE.md](DATA_LICENSE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details:

- **Source Code (`*.py`, `assets/`, `tests/`, `.streamlit/`, `setup.py`):** Maintained by [Mohd-Abd-Khan](https://github.com/Mohd-Abd-Khan). No repository `LICENSE` file is assigned yet pending verification of final code licensing terms.
- **Bitext Dataset & Derived Artifacts (`eval/splits.jsonl`, `eval/retrieval_ground_truth_*.jsonl`, `documents.json`, `chroma_db/`, per-query `.jsonl` logs, and error `.csv` files):** Derived from [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), Copyright (c) Bitext Innovations, licensed under **CDLA-Sharing-1.0** ([https://cdla.dev/sharing-1-0/](https://cdla.dev/sharing-1-0/)).
- **Pretrained Models:** `BAAI/bge-small-en-v1.5` (**MIT**) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (**Apache-2.0**).
- **Python Dependencies:** Listed in `requirements.txt` under permissive OSI licenses (`Apache-2.0`, `BSD-3-Clause`, `MIT`, `Zlib`).

---

## Maintainer

- **GitHub:** [https://github.com/Mohd-Abd-Khan](https://github.com/Mohd-Abd-Khan)
- **Repository:** [https://github.com/Mohd-Abd-Khan/answergate-rag](https://github.com/Mohd-Abd-Khan/answergate-rag)

---

## Disclaimer

AnswerGate RAG is a research and demonstration project.

It provides answers from an indexed static knowledge base and does not have access to real customer accounts, private transactions, order systems, payment systems, or live delivery information.

It should not be treated as an authorized operational customer-service agent without additional security, privacy, policy, and system-integration controls.