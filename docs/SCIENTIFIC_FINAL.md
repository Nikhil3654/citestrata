# CiteStrata
## Adaptive Evidence Selection for Scientific Question Answering with a Fixed 4B Reader

**Research report · Version 1.0 · December 2026**
[Results](../README.md) · [Reproduction guide](REPRODUCE.md) · [Original protocols](../artifacts/README.md)

### Abstract

Scientific readers must find supporting text in long papers, decide when the evidence is sufficient and identify which passages justify their answers. We study these decisions separately. On 1,451 official QASPER test questions, changing paragraph selection and expanding context after abstention increased Answer F1 by 5.31 points with a fixed, previously adapted 4B reader. Expansion reduced Evidence F1 slightly relative to the shorter reranked context. In a second experiment on 496 validation questions, selecting citations after generation increased Evidence F1 by 20.27 points relative to citing the entire answer context. These results suggest that readers benefit from access to material beyond the paragraphs they should return as citations.

### 1. Experimental question

How does the evidence policy affect answer quality when the reader, decoding policy and source paper stay fixed? And once the answer exists, does it help locate the paragraphs that should accompany it?

The first comparison varies retrieval order and the amount of text available. The second holds every generated answer fixed. The study is limited to questions paired with a known source paper. It does not evaluate corpus-wide document discovery.

### 2. Protocol and controls

QASPER v0.3 contains 888 training papers, 281 validation papers and 416 test papers. The historical development sample of 253 questions came from the training partition. The [split audit](../artifacts/scientific_benchmark_v5/split_audit.json) found zero overlap between test identifiers and the recorded training and validation sets. It cannot rule out exposure during model pretraining.

#### Selecting context

BGE-small-en-v1.5 ranks 220-word windows with 40 words of overlap. For dense retrieval, we retain the order of first occurrence of each paragraph in the top 80 windows. For the reranked condition, Qwen3-Reranker-4B scores those windows. A paragraph enters the ranked list only once. Maximal marginal relevance combines rank with a lexical diversity term weighted at 0.25. Both initial contexts have the same caps of ten paragraphs and 2,048 prompt tokens.

The reader is Qwen3-4B with a previously trained epoch-one QLoRA adapter, NF4 quantization, greedy decoding, thinking disabled and a 256-token output limit. If the reader explicitly abstains, the adaptive policy retains its initial paragraphs and adds further passages up to 24 paragraphs and 4,096 prompt tokens. It retries only when the prompt changes. Empty, abstaining and token-limited retries leave the original answer in place.

#### Evaluation

We locked the four conditions before test inference. The [benchmark code](../scripts/scientific_benchmark_v5.py) writes and hashes predictions before scoring them against the reference answers. The official evaluator measures overlap of answer tokens and agreement with reference evidence paragraphs. We report both on a 0–100 scale across all questions. Each arm returned 1,451 predictions. A question with an abstention contributes to the evaluation.

In the first experiment, a nonempty substantive answer returns the entire answer-producing context as evidence. An abstention returns no paragraphs. This protocol can penalize a reader that uses a broader context to identify the correct answer.

### 3. Results on the official test

| Change | Answer F1 difference | 95% paired interval |
|---|---:|---:|
| Apply the trained adapter to the dense reader | +8.68 | [+6.45, +10.86] |
| Add reranking and diversity to tuned dense | +3.88 | [+2.31, +5.48] |
| Add expansion to tuned MMR | +1.43 | [+0.78, +2.07] |
| Combined evidence changes vs tuned dense | **+5.31** | **[+3.72, +6.94]** |

The last row is a retrospective direct comparison using the same predictions and bootstrap procedure. It overlaps the previous two rows. The 14.00-point difference from the untuned control includes the training effect. The reranking contrast combines two changes, so it cannot identify how much each component contributes individually.

We draw 416 papers with replacement 4,000 times using seed 42. In each draw we sum the paired per-question F1 differences across sampled papers, then divide by the number of sampled questions. The endpoints are the 2.5th and 97.5th percentiles. Questions from the same paper stay together. These intervals describe sampling uncertainty conditional on the saved runs. They do not capture variation across training seeds.

#### What changed when we expanded?

| Diagnostic | Tuned dense | Reranked MMR | Adaptive |
|---|---:|---:|---:|
| False abstentions | 337 | 241 | 189 |
| Missed abstentions | 19 | 19 | 21 |
| Mean generation time, seconds | 2.78 | 2.96 | 4.44 |
| Mean amortized retrieval time, seconds | 0.06 | 6.67 | 6.67 |
| Evidence F1 | 22.51 | **25.65** | 25.11 |

Expansion reduced false abstentions by 52 relative to MMR, with two more missed abstentions. The reader used a second pass on 379 of 1,451 questions. It accepted 62 retries. Of the 1,451 paired scores, 44 rose, seven fell and 1,400 tied. Timings reflect the archived GPU workflow, including retry generation, and are unsuitable as web-service latency estimates.

A difficult group remained. On 167 of 177 false abstentions with annotated text, the context included at least one annotated passage. A retrieval hit can still leave the reader without enough information to answer. Abstractive Answer F1 was 21.93, compared with 56.72 for extractive responses under the official evaluator's answer-type assignment.

[Full metrics](../artifacts/scientific_benchmark_v5/summary.json) · [Runtime](../artifacts/scientific_benchmark_v5/run_identity.json) · [Protocol](../artifacts/scientific_benchmark_v5/protocol.json)

### 4. Selecting citations after generation

We trained a MiniLM cross-encoder for three epochs on 20,885 labelled training pairs. During training the selector sees reference answers with a 25% answer-masking rate. At evaluation it receives generated answers. We calibrated the selection policy on 509 questions from 141 validation papers and evaluated it on a disjoint 496 questions from 140 other validation papers. The selector retains at most eight paragraphs within 1.0 score unit of the best paragraph in the answer context.

| Paired change on confirmation | Evidence F1 difference | 95% paired interval |
|---|---:|---:|
| All context to answer-aware | +20.27 | [+16.89, +23.63] |
| Masked answer to answer-aware | +6.97 | [+4.48, +9.46] |

Showing the answer to the same selector improved Evidence F1 over the masked control. The change from 7.91 to 1.24 mean citations represents 84.31% fewer returned paragraphs. Compared with citing all context, 215 scores improved, 97 worsened and 184 tied. The model ranks relevance. Individual citations still need human review for factual support.

The confirmation study used identical answers across policies, all scoring 44.61 Answer F1. Its 40.91 Evidence F1 cannot be paired with 55.67 Answer F1 as a single test result. We have no official test estimate for the combined reader and selector.

[Five controls](../artifacts/scientific_evidence_v6/comparison.csv) · [Calibration](../artifacts/scientific_evidence_v6/citation_policy.json) · [Protocol](../artifacts/scientific_evidence_v6/protocol_v6.json)

### 5. Follow-up experiments

These experiments reused the 509 calibration questions. They informed the decision to retain the existing reader. They carry no independent test claim.

| Variation | Answer F1 | Difference from 43.75 | 95% paired interval |
|---|---:|---:|---:|
| [Synthesis prompt](SCIENTIFIC_READER_V7_RESULTS.md) | 40.93 | −2.82 | [−4.51, −1.29] |
| [Three focused passages with fallback](SCIENTIFIC_READER_V71_RESULTS.md) | 41.87 | −1.87 | [−4.38, +0.69] |
| [Cross-fitted full verifier](SCIENTIFIC_READER_V72_RESULTS.md) | 43.85 | +0.10 | [−1.80, +2.00] |

On a matched subset of 409 questions, replacing retrieved context with annotated evidence raised F1 from 45.33 to 59.55. This diagnostic uses reference labels unavailable at inference. It helps explain why evidence quality remains worth studying. The proposed larger-reader trial was never run.

### 6. Boundaries and conclusion

The same tuned reader answered more accurately when a separate reranker selected diverse paragraphs and an abstention triggered another opportunity to read. This used more computation. A separate validation experiment found that citation selection benefited from seeing the generated answer. Together these observations motivate giving the reader a richer context than the citation list shown to a user.

The benchmark uses structured paper text. There is no figure recognition or OCR. The [PDF smoke check](SMOKE.md) exercises page extraction and abstention only. Generalization to arbitrary PDFs, multi-paper search and other scientific domains remains unmeasured.

### Reference

Dasigi, Lo, Beltagy, Cohan, Smith and Gardner (2021). [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://aclanthology.org/2021.naacl-main.365/). NAACL.
