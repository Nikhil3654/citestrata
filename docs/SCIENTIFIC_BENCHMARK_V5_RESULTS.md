# PaperLens V5 — frozen official benchmark

Finalized 29 December 2026. The original four arms were specified before official test inference. Results use the official QASPER v0.3 evaluator on all 1,451 held-out questions over 416 source papers. The source paper is supplied to retrieval (not corpus-level paper search).

| Arm | Answer F1 (%) | Evidence F1 (%) | Exact match (%) |
|---|---:|---:|---:|
| Frozen dense | 41.67 | 20.05 | 22.12 |
| Tuned dense | 50.35 | 22.51 | 35.15 |
| Tuned MMR | 54.24 | 25.65 | 36.39 |
| Adaptive (primary) | **55.67** | 25.11 | **36.80** |

| Paired comparison | Delta Answer F1 (points) | 95% paper-clustered interval |
|---|---:|---:|
| Tuned dense vs frozen dense | +8.68 | [+6.45, +10.86] |
| Tuned MMR vs tuned dense | +3.88 | [+2.31, +5.48] |
| Adaptive vs tuned MMR | +1.43 | [+0.78, +2.07] |
| Adaptive vs frozen dense | +14.00 | [+11.65, +16.33] |

The primary arm improves Answer F1 by 33.59% relatively versus the frozen reader control. Evidence F1 is slightly lower than tuned MMR. On the conservative 1,198-question subset without any float annotation, Answer F1 is 59.65% and Evidence F1 is 26.70%. This subset is not asserted identical to the original paper's text-answerable experimental subset. The original 2021 LED baseline (33.63 Answer F1, text-restricted protocol) is historical context only; do not claim controlled superiority or state-of-the-art.

The audit confirms zero paper/question overlap across official train/test, dev/test, and known historical questions/test. It cannot assess model pretraining exposure. All 5,804 prediction IDs and checksums were verified from the original archive; the four Answer F1 means were independently recomputed. All 253 historical MMR prompts matched. The live smoke output was not retained after session restoration.

## Where V6 should improve

- Evidence selection: adaptive context recall 87.51% (on questions with gold text), official Evidence F1 25.11%. The answer-producing context is not necessarily the minimal supporting citation set.
- Answer synthesis: official abstractive Answer F1 21.93%.
- False abstentions: 189; for 167 of 177 false-abstention cases with annotated text, the model context contained at least some annotated evidence.
- Adaptive expansion accepted 62 of 379 attempts; 44 questions improved, 7 worsened, 1,400 were unchanged in Answer F1 versus tuned MMR.

V5 results are fixed. Do not use the official test as a new tuning split. V6 development uses official train/dev only; new held-out or external confirmation should be reserved for after the V6 protocol is locked.

## Preservation

Aggregate machine-readable results: `artifacts/scientific_benchmark_v5/`. Save the original uploaded results ZIP, original V5 input ZIP (including exact epoch-1 adapter), final code, and any resume archive in private backup storage. Do not include the original results/predictions, model weights, dataset contents, or checkpoints in Git.

Reference: [Dasigi et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.365/).
