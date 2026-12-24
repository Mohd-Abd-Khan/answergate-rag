# Leakage-Free Ground Truth V1 — final report

- generated: `2026-12-24T04:30:53.814674+00:00`
- git commit: `8384e2dbf17b714f3706010abe84b0c8ebca7036`
- status: **COMPLETE**

## Dataset and split

| field | value |
|---|---|
| dataset | `data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` |
| sha256 | `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434` |
| raw rows | 26872 |
| unique intents | 27 |
| unique normalised groups | 24073 |
| split unit | `(intent, normalise(instruction))` |
| seed | 13 |
| rows by split | {'corpus': 25314, 'dev': 620, 'test': 938} |
| groups by split | {'corpus': 22723, 'dev': 540, 'test': 810} |

## Leakage prevention

- `dev_rows_entering_corpus`: 0
- `test_rows_entering_corpus`: 0
- `dev_rows_sampled_for_documents`: 0
- `test_rows_sampled_for_documents`: 0
- `verified_by`: eval/corpus_build_manifest.json
- `dev_rows_in_corpus_input`: 0
- `dev_rows_sampled`: 0
- `test_rows_in_corpus_input`: 0
- `test_rows_sampled`: 0

## Corpus

| field | value |
|---|---|
| previous corpus version | `a3a8c488443b847d` |
| new corpus version | `815b00f52729de7b` |
| documents | 27 |
| chunks | 432 |
| embedding model | `BAAI/bge-small-en-v1.5` (dim 384) |
| reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

## Ground truth

- positives: {'dev': 540, 'test': 810}
- negatives: {'dev': 80, 'test': 130, 'total': 210} — `auto_curated_unreviewed`
- granularity: document_level
- chunk level: not implemented in V1 - requires manual annotation
- section level: not implemented in V1 - requires manual annotation

## Dev calibration

- selected `ABSTAIN_FLOOR` = **0.7825**
- balanced accuracy 0.8727, F1 0.9216, precision 0.9792, recall 0.8704
- false answer rate 0.1250, false refusal rate 0.1296
- confusion matrix: {'false_negative': 70, 'false_positive': 10, 'true_negative': 70, 'true_positive': 470}

## Test retrieval (strict — official)

| metric | value | 95% CI |
|---|---|---|
| Hit@1 | 0.9259 | [0.9074, 0.9432] |
| Hit@3 | 0.9914 | [0.984, 0.9975] |
| Hit@5 | 1.0000 | [1.0, 1.0] |
| MRR | 0.9592 | [0.9489, 0.9686] |
| Category Accuracy@1 | 0.9926 | — |
| Document Context Recall | 0.9790 | [0.9691, 0.9877] |
| Document Context Precision | 0.7070 | — |

## Test retrieval (lenient — diagnostic only)

- Hit@1 0.9926, Hit@3 0.9988, Hit@5 1.0000, MRR 0.9960
- A same-category sibling document counts as correct. Not the official result.

## Test answerability

- threshold 0.7825 loaded from `eval/results/abstention_dev_summary.json` (tuned here: False)
- accuracy 0.8777, balanced accuracy 0.8644, F1 0.9256
- precision 0.9728, recall 0.8827
- false answer rate 0.1538, false refusal rate 0.1173
- confusion matrix: {'false_negative': 95, 'false_positive': 20, 'true_negative': 110, 'true_positive': 715}

## Steps

| step | status | seconds |
|---|---|---|
| splits | PASS | 5.0 |
| rebuild corpus | SKIPPED | 0.0 |
| export ground truth | SKIPPED | 0.0 |
| negative ground truth | PASS | 0.2 |
| unit tests | PASS | 13.9 |
| calibrate on dev | SKIPPED | 0.0 |
| dev retrieval evaluation | SKIPPED | 0.0 |
| test retrieval evaluation | SKIPPED | 0.0 |
| test answerability evaluation | SKIPPED | 0.0 |

## Limitations

- Negative ground truth is auto-curated and has not been reviewed by a human.
- Chunk-level ground truth is not implemented (requires manual annotation).
- Section-level ground truth is not implemented (requires manual annotation).
- Generation correctness and faithfulness are not evaluated and not human-validated.
- Reference answers are provided for future graded scoring; exact match or ROUGE against them would be misleading because the corpus is distilled, not copied.
