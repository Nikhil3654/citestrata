# PaperLens V6 — frozen validation confirmation results

V6 isolates citation selection from answer generation. All arms use identical answers from the frozen V5 adaptive reader. Official QASPER train: 888 papers / 2,593 questions; 20,885 supervised pairs with 3,671 positives and 17,214 negatives. Official dev: calibration 141 papers / 509 questions, confirmation 140 papers / 496 questions, paper-disjoint. No official test data loaded.

| Arm | Answer F1 (%) | Evidence F1 (%) | Text Evidence F1 (%) | Mean citations |
|---|---:|---:|---:|---:|
| All context | 44.61 | 20.64 | 24.34 | 7.91 |
| Top 3 context | 44.61 | 29.57 | 33.44 | 2.24 |
| Lexical top 3 | 44.61 | 30.23 | 34.10 | 2.24 |
| Learned question-only | 44.61 | 33.94 | 37.78 | 1.69 |
| Answer-aware (primary) | 44.61 | **40.91** | **44.80** | **1.24** |

Evidence F1 improvement: +20.27 points (95% paper-clustered paired bootstrap interval +16.89 to +23.63; 4,000 draws); +98.24% relative. Total returned citations decreased by 84.31%, not necessarily all irrelevant. Against the same model with masked answer, +6.97 points (+4.48 to +9.46). All five arms have identical answers and select only from the answer-producing context. Among 496 questions, 215 improved, 97 worsened and 184 were unchanged in evidence F1 versus all-context. All archived predictions, means, paired intervals, split memberships and source hashes were checked. Training loss 1.15985 → 0.73365 → 0.65298.

The locked citation policy is score margin 1.0 (up to 8 paragraphs; score relative to the highest). This is a separate validation result, not directly comparable to V5 official test scores. Gold training answers differ from generated inference answers. The learned question-only arm is an answer-masking ablation of the same trained model. Keep the trained selector weights privately alongside the results; they are not contained in the aggregate result ZIP.

See `artifacts/scientific_evidence_v6/` for aggregate metrics, policy and provenance. V7 development uses only V6 calibration papers, not the V6 confirmation questions or the official test. Reserve a new independent benchmark for final evaluation.
