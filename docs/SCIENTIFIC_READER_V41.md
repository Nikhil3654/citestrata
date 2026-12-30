# PaperLens V4.1 — calibrated answerability and evidence verification

## Motivation

V4 additional training completed for both matched arms. The control selected the initial epoch-zero adapter and reproduced V3 MMR Answer F1, 37.5711%. Retrieval-aware tuning selected epoch one with lower inner-validation NLL but fell to 33.7945% on the same 253 development questions. False abstentions increased 49 → 96 and answerability accuracy fell 75.10% → 58.50%. In 132 development questions with complete annotated evidence in the supplied V3 MMR context, false abstentions increased 24 → 52. The paper-clustered paired F1 difference was −3.78 points, 95% interval [−8.14, +0.17]. This motivated a targeted abstention-recovery experiment.

## Frozen data and model

The private input archive is built from the verified V3 candidate and result archives, V4 inputs, V4 dataset and complete V4 cached retrieval scores. Input construction verifies checksum manifests and exact paper-local candidate IDs. No new retriever or reranker inference is required.

- Model: Qwen/Qwen3-4B, revision 1cfa9a7208912126459214e8b04321603b3df60c. The original successful epoch-one LoRA adapter is byte-identical to V3 and V4 control. NF4 double quantization, FP16 SDPA. No parameter updates.
- Calibration: all 183 eligible questions from 72 inner-validation papers, including the 51 answerable examples with incomplete annotated coverage excluded by V4 training-data selection. 170 answerable and 13 genuinely unanswerable. One already selected original human answer per question.
- Internal development: all 253 original questions from 88 different papers. All previous reference answers are retained. The baseline MMR prompt strings, paragraph IDs, hashes and token counts are preserved exactly.
- Retrieval: cached BGE dense top-80 and Qwen3-Reranker-4B scores. Complete paragraphs ordered by the existing MMR implementation. Neither development nor calibration answer labels enter the inference prompts or evidence selection.
- The base prompt is capped at 2,048 tokens and 10 distinct paragraphs. Expanded context preserves the baseline paragraph sequence and appends additional unique whole paragraphs in the cached MMR order, up to 24 and 4,096 prompt tokens. No truncation. The verifier prompt is separately capped at 4,608 tokens.

## Candidate generation and verification

1. Generate the canonical original MMR response using the preserved tuned adapter and greedy decoding (256 new tokens).
2. Preserve every non-abstaining baseline answer. This experiment targets abstention only, so hallucinated baseline answers remain outside the proposed repair.
3. For explicit baseline Unanswerable responses, generate an expanded-context response using the same trained adapter when more evidence can be included.
4. Generate another candidate with a different, evidence-grounded proposal prompt and the original base model with LoRA disabled. This provides a second opinion without loading another checkpoint. An empty, Unanswerable or token-limited candidate cannot be selected.
5. For every eligible candidate, score a Yes/No evidence-verification prompt with the adapter disabled. The raw margin is logit(Yes) − logit(No). Use the same evidence supplied to the candidate generator; if the verifier input exceeds its token cap, do not accept the candidate.
6. The verified policy tries the expanded candidate first and then the review candidate if necessary. A candidate must meet the frozen threshold; otherwise preserve the baseline abstention. Offline evaluation generates both alternatives for comparability and reports all GPU calls. Future serving can short-circuit after the first passing candidate.

The verifier uses the same base backbone as both readers and is correlated with them, especially the second-opinion candidate. A high margin is a model judgment, not proof of factual support.

## Preregistered calibration

Threshold candidates are −2, 0, 2, 4, 6, 8 and 10 in raw verifier-logit units. Evaluate all seven only on the 183 calibration questions. A threshold is eligible if it:

- improves Answer F1 by at least 0.25 percentage points;
- reduces false abstentions;
- introduces zero additional missed abstentions compared with the calibration baseline.

Choose highest calibration Answer F1, breaking ties by the stricter threshold. If none qualifies, select the baseline policy. The choice is locked with an input manifest SHA, calibration run-plan SHA, and canonical hash of every cached calibration prediction. It is reconstructed and checked on resume. No threshold changes using development results.

Development reports the original baseline, expansion-only diagnostic, unverified expanded/review diagnostic, and calibration-selected policy. Only the calibration-selected policy can be considered for promotion. We evaluate all 253 development questions and compute paired 95% paper-clustered bootstrap intervals (4,000 draws, seed 42) for Answer F1 and answerability accuracy. We also report answer-type and original-evidence-coverage subgroup results, rescue counts, newly missed abstentions, and baseline parity against V3. Baseline parity requires at least 95% normalized answer agreement and a difference no greater than 0.5 F1 points.

The calibration safety criterion is empirical and cannot guarantee zero added missed abstentions on new data. Thirteen unanswerable calibration questions are a small sample, and calibration uses a single original target reference. Answer F1 rewards token overlap, and answerability accuracy alone does not establish factual accuracy. Development has been used repeatedly for design, so final comparison against external research requires an untouched official held-out evaluation.

## Kaggle instructions

1. Create one private Kaggle dataset using PaperLens_Reader_V41_Inputs.zip. Import PaperLens_Scientific_Reader_V41.ipynb. Attach only this private dataset, with Internet on and GPU T4 x2.
2. Run all cells with MODE="smoke". The smoke run uses 12 calibration questions and exercises actual generation and verification, no policy selection. It uses a separate output folder.
3. After smoke passes, change MODE="all", rerun the settings cell and Section 5 to calibrate, freeze the policy and evaluate. Alternatively, use MODE="calibrate" first and later MODE="all" or "evaluate" to continue. No additional GPU training or reranking.
4. Download scientific_reader_v41_calibration_results.zip and scientific_reader_v41_results.zip when available, and scientific_reader_v41_resume.zip periodically. Use MAX_MINUTES if you want training-free inference to pause automatically. The limit covers model download/inference after the package and input checks. GPU worker caches are saved after each complete question and the resume ZIP is refreshed while workers run.
5. Resume with the private inputs and saved resume ZIP attached to a fresh session. The notebook detects one resume ZIP with the exact name. If there are several, give RESUME_ZIP the correct path. Keep the same GPU count, type, code and package versions. Use MODE="all" to reconstruct the frozen policy and complete both stages. Do not resume from smoke.
6. Preserve original reader adapter. There are no new model weights to download. If no calibrated policy qualifies or baseline parity fails, keep the V3 pipeline and report the diagnostic outcome without choosing new thresholds based on development F1.

## Local reproducibility

Extract the code archive into the existing repository, on the scientific-ranking branch. The notebook embeds the two runtime scripts to avoid requiring a GitHub checkout in Kaggle.

CPU tests: python -m unittest discover -s tests -p test_scientific_reader_v41.py -v

Private preparation script: python scripts/prepare_scientific_reader_v41_inputs.py --v4-inputs PATH --v4-dataset PATH --v4-resume PATH --v3-inputs PATH --v3-results PATH --out PRIVATE_FOLDER --zip OUTPUT_ZIP

The input archive is private; never commit it, model adapters, per-question predictions or caches to a public repository. The code bundle contains only source, notebook, documentation and tests.

## Verification status

Source manifests verified, original V3 MMR Answer F1 reproduced by scoring its saved predictions (37.5711), and all 436 prompts and candidate inventories validated against their source outputs. Ten CPU tests cover the calibration rule, safe fallback, paragraph preservation, cache resumption, and paired metrics. A full synthetic replay exercised both calibration and development reporting paths using artificial rescue candidates and margins. It does not provide measured model performance. The actual CUDA model inference, verification margins and exact tokenizer budget checks must run in Kaggle.
