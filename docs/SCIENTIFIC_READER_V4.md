# PaperLens V4 — retrieval-conditioned reader

## Motivation

V3 MMR selected whole paragraphs under a fixed 2,048-token prompt budget and raised internal development Answer F1 from the original frozen reader's 30.40% to 37.57% (after V1 fine-tuning and V3 evidence selection). V3 adjacent selection reached 38.02%. MMR is the frozen V4 comparison context; it was selected for the text-evidence subgroup, not because it had the highest overall dev F1. On the MMR complete-evidence subgroup of 132 questions the reader scored 42.36%; the same questions with gold-only context scored 54.12%. 24 answerable questions with full annotated coverage still resulted in false abstention; 23 of them did not abstain when given gold-only context. These are diagnostics, not a causal experiment. They suggest reader susceptibility to distractors and the gap between gold-assisted training and deployed retrieval.

## Research question

Does additional fine-tuning on real retrieved, noisy contexts improve the reader more than the same additional fine-tuning on the previous gold-assisted training data?

- Original QASPER training corpus revision and original reader paper splits retained. Of 2,218 questions in the train/inner-validation groups, 1,802 had eligible original reader labels: 1,619 train and 183 validation. 50 pilot and 88 internal dev papers are excluded.
- Use BGE-small-en-v1.5 top-80 dense retrieval and Qwen3-Reranker-4B, pinned revisions, 4-bit NF4 FP16 reranking. Policies assigned deterministically per training question (ranked, adjacent, MMR), and MMR for inner validation. Whole paragraphs only, prompt token budget 2,048.
- Filter answerable retrieved examples unless all original selected annotation's gold paragraph IDs are included. Preserve original human-unanswerable labels. Don't create synthetic unanswerable labels for retrieval failures.
- Control and retrieval use identical replay rows plus an extra matched view for each accepted retrieval example. Match target, question, example count, and training procedure. The original control view can itself include gold-inserted distractors. Different prompt lengths mean FLOPs and batch counts might differ slightly. Validation includes only accepted retrieval contexts, so validation NLL is not an unbiased measure of deployment performance.
- Optional balanced arm has the same number of rows, deterministic target mixture 45% extractive / 25% abstractive / 15% boolean / 15% none. A separate exploratory experiment; not a prerequisite.
- Initial Qwen3-4B epoch-one LoRA adapter verified byte-for-byte; rank 16, alpha 32, q/v projections, FP16 NF4 double quant, LR 3e-5, batch 8, seed 42, 2 epochs. Select minimum common inner-validation NLL including epoch 0. Do not select checkpoint by development F1.
- Evaluate all 253 internal dev questions under the original V3 MMR prompts. Fresh initial-adapter baseline parity must be within 0.5 F1 points and at least 95% normalized answer agreement with the historical MMR baseline. Report all answer types, exact match, false/missed abstentions, and paper-clustered paired 95% bootstrap interval (4,000 draws). Compare retrieval minus control directly.
- Development set has been repeatedly used for model design, so it is not a held-out test. Freeze the final pipeline and run a distinct official held-out evaluation before making external research comparisons. No external benchmark or SOTA claim is justified yet.

## Kaggle workflow

1. Create one private dataset using PaperLens_Reader_V4_Inputs.zip. No old checkpoints or extra previous datasets required.
2. Import PaperLens_Scientific_Reader_V4_Preparation.ipynb and attach only that dataset. Internet on; GPU T4 x2. Run smoke, then full. Preserve the retrieval resume ZIP, particularly before quota or session expiry. Full preparation is far more compute than V2's 253-question experiment. If restoring ZIP, fresh working output folder plus exact path in RESUME_ZIP; preserve GPU count and versions. Do not use the smoke artifact for training.
3. Save scientific_reader_v4_dataset.zip and dataset audit. Create a new private Kaggle dataset from the ZIP.
4. Import PaperLens_Scientific_Reader_V4_Training.ipynb, attach only the new full prepared dataset. Run smoke for control. Set MODE=all and train control. Save checkpoint, adapter and results ZIP. For retrieval change ARM, smoke if desired, then all. Same hyperparameters and GPU count. Balanced is optional.
5. Compare results using `python scripts/compare_scientific_reader_v4.py CONTROL_RESULTS.zip RETRIEVAL_RESULTS.zip`. Analyze the full paired interval, baseline parity, subgroup scores and errors. A negative or null outcome is still a useful result. Do not repeatedly change configuration based on the same internal dev score.

## Resume and safety

Both stages check dataset manifests before downloading weights. CUDA checks are real, not UI-based. The notebooks embed code, don't require a clone, and do not install a new torch wheel. Reranking caches are scores, not weights. Resume archives contain research inputs or outputs and should stay private. Training checkpoints saved every 25 optimizer steps, on epoch boundaries, and at a configured time cap. Set MAX_MINUTES to leave time to download before quota. If Kaggle resets, reattach the saved raw checkpoint and point RESUME_CHECKPOINT to it; same arm/code/data/GPU count/runtime required. Per-rank evaluation outputs can be retained in the checkpoint folder to resume generation.

The code archive contains no private datasets, adapters, or result files. Use the existing scientific-ranking branch; do not commit the private ZIP or weights. The data-preparation and training notebooks are separate to reduce wasted GPU time and allow review between stages.

## Validation scope

The input was assembled from the original locally available files and verified with checksums; the real GPU retrieval/training computations still need to run on Kaggle. Python syntax and synthetic unit tests were locally checked. Simulated score and tokenizer tests, if used, are path tests only, not evidence of model quality or actual token budgets.
