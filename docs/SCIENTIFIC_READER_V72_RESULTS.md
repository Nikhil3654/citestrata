# V7.2 candidate verification — completed ablation

509 calibration questions from 141 papers, five paper-disjoint folds, original V7.1 candidate answers unchanged. Original 4B reader/adaptive baseline remains frozen. Official test and V6 confirmation excluded.

| Arm | Answer F1 | Exact match | Answerability accuracy | False / missed abstentions |
|---|---:|---:|---:|---:|
| Adaptive baseline | 43.75 | 25.74 | 79.57 | 81 / 15 |
| Agreement | 43.67 | 25.74 | 77.45 | 92 / 14 |
| OOF structure | 43.95 | 25.15 | 83.19 | 60 / 19 |
| OOF lexical | 44.02 | 24.95 | 83.19 | 61 / 18 |
| OOF full | 43.85 | 25.74 | 81.91 | 69 / 16 |

Primary comparison full vs baseline +0.10 points, paired paper-cluster 95% interval [-1.80,+2.00]. Lexical vs baseline +0.28 [-1.39,+1.91]. Structural vs baseline +0.20 [-1.53,+1.89]. None demonstrates a statistically convincing F1 improvement. Full model changed 118 selections: 49 wins, 23 ties, 46 losses. Added learned relevance features did not establish benefit over lexical or structural controls. Answerability improvement has a false/missed abstention trade-off.

All three candidates achieved zero F1 on 127/509 questions, including 44/83 fixed abstractive questions. Retrospective oracle best-of-three 52.68 F1 is label-informed, not deployed. F1 target only; V6 relevance logits are not factual entailment.

**Decision:** preserve existing baseline. Do not promote verifier or use calibration-selected parameters for independent claims. The proposed V8.1 larger-reader comparison was never run.
