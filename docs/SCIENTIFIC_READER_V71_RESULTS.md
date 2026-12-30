# V7.1 focused reader — completed ablation

Scope: 509 calibration questions from 141 papers. V6 confirmation (496 questions) and official QASPER test untouched. Source, paired cohort, F1 and bootstrap intervals verified from original result archive. Exact adaptive answer parity with V7.

| Arm | Answer F1 | Exact match | Answerability accuracy | Context coverage |
|---|---:|---:|---:|---:|
| Adaptive baseline | 43.75 | 25.74 | 79.57 | 80.78 |
| Base MMR | 43.66 | 26.33 | 77.23 | 79.83 |
| Original top 3 | 40.41 | 23.77 | 75.74 | 55.26 |
| Focus top 3 | 41.24 | 23.58 | 80.43 | 54.40 |
| Focus top 5 | 42.17 | 25.34 | 70.43 | 68.55 |
| Focus3 fallback | 41.87 | 23.18 | 84.89 | 60.57 |

Primary fallback versus adaptive: -1.87 points (95% paired paper-cluster interval -4.38 to +0.69). Focus top 3 vs ordinary top 3: +0.83 points (-1.75 to +3.62). No established accuracy improvement. Fallback reduced false abstentions from 81 to 52 but increased missed abstentions from 15 to 19. Final prompt tokens fell from 1,446 to 683 (~52.8% reduction); cached estimated generation seconds from 4.20 to 3.15 (~25% reduction), not measured end-to-end latency. Context coverage is not citation F1.

Coverage dropped on 187 questions (mean F1 change -7.68pp vs adaptive); 269 had preserved/improved measured coverage (+0.96pp), 53 had no applicable annotated text coverage. This is a descriptive association, not a causal experiment per subgroup.

Offline candidate oracle (reference-aware, not deployable): best of adaptive + focused 3 + focused 5 gives 52.68 Answer F1; 51 of 178 baseline zero-F1 questions recovered to positive F1. Best of all five distinct reader configurations: 55.34. These diagnostic scores motivate candidate verification, not a claim of achieved model performance.

Decision: retain adaptive baseline. V7.2 uses cached candidate predictions with paper-disjoint cross-fitting and answer-aware V6 relevance features; confirmation remains untouched.
