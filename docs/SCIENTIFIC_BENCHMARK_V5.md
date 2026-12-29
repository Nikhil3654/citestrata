# PaperLens V5: official held-out QASPER benchmark

## Purpose

The earlier evaluation runs used a 253-question, 88-paper internal development subset of QASPER's official training partition. V4.2 selected evidence expansion alone (38.25 development Answer F1 versus 37.57 without expansion). The 0.68 percentage-point gain had a paired interval spanning zero. This benchmark evaluates the locked pipelines on the complete official v0.3 held-out test, not another training round.

The primary arm is **adaptive**, declared before official test inference. The controls are **frozen_dense**, **tuned_dense**, and **tuned_mmr**. The dense-only controls are new definitions; they are not the historical frozen 30.40 development control. Use paired, paper-clustered bootstrap intervals (4,000 resamples, seed 42), and report all arms, not only the best score.

## Fixed system

- Paper-scoped retrieval (source paper is supplied by QASPER); 220-word chunks, 40-word overlap.
- BAAI/bge-small-en-v1.5, revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a; normalized vector similarity, top 80.
- Qwen/Qwen3-Reranker-4B, revision 22e683669bc0f0bd69640a1354a6d0aebcfeede5, NF4 4 bit, 1024 token limit, batch 8. Original question-document instruction.
- Rank-based MMR with lexical diversity weight 0.25; original paragraph packing and 2048-token/10-paragraph base budget.
- Qwen/Qwen3-4B, revision 1cfa9a7208912126459214e8b04321603b3df60c; original epoch-1 QLoRA adapter, SHA-256 94cbd62bc44e944c6142997305c4b9a5d2c829cbe86656a5f011f6e6da8dca69.
- Reader: NF4 double quantization FP16, greedy non-thinking, maximum 256 newly generated tokens; exact V4.2 prompt templates.
- Expansion preserves base paragraphs and adds MMR paragraphs, up to 4096 tokens/24 paragraphs. Trigger only on normalized exact Unanswerable. Accept only a nonempty non-abstaining result that did not hit the generation limit. Retains the original review-prompt budgeting but does not generate a review or invoke FLAN-T5.

The private original-model-input bundle contains its own immutable protocol, historical IDs/manifests, adapter/tokenizer, and 253 label-free development replay records. It is not a GitHub code artifact; do not commit it or checkpoints.

## Run

1. Create a Kaggle notebook from `notebooks/PaperLens_Scientific_Benchmark_V5.ipynb`.
2. Attach `PaperLens_V5_Inputs.zip` as a private Kaggle dataset. Both ZIP and extracted inputs work. Select GPU T4 x2 and Internet On.
3. Run settings, embedded source, input verification and pinned installation. No GitHub clone or training data upload is required.
4. Prepare verifies original QASPER archive SHA-256 hashes, checks that historical manifests correspond to the official 888 train papers, ensures train/dev/test do not intersect, and writes sanitized questions. Test should contain 416 papers and 1,451 questions. The audit cannot assess base-model pretraining exposure or unavailable runs.
5. The saved development prompts and cached expansions must reproduce, then the 8-question live development smoke test runs both GPU stages. This detects drift; do not tune against official test.
6. Run official retrieval, save the resume archive, run official reader, then official scoring. The final result is `/kaggle/working/paperlens_v5/scientific_benchmark_v5_results.zip`.
7. To restart, attach the original inputs and the newest `scientific_benchmark_v5_resume.zip`. Run sections 1–5 and resume unfinished stages. The resume plan includes source, questions, manifests, protocol, GPU type and runtime versions; mismatch is an intentional error. A periodic ZIP is not durable unless downloaded or preserved as Kaggle notebook output.

The notebook runs a separate subprocess per visible GPU. It preserves installed CUDA PyTorch and pins model libraries; the reader runtime matches the prior successful reader versions. The retrieval transformer/sentence-transformer versions differ from V2 for compatibility with the reader; actual GPU equivalence is not guaranteed and is measured on eight historical examples. The entire official held-out evaluation has not been executed during local packaging.

## Evaluation

The original official evaluator is taken from the checksummed public release archive. Freeze all prediction files before scoring. It returns Answer F1, Evidence F1 and answer-type metrics; the project also reports answerability, evidence recall/hit, exact match, generation time and context-only evidence metrics. Predicted evidence corresponds to the original source paragraphs selected into the answer-producing context; exact abstentions/empty answers output no evidence. The project does not process table/figure images.

The primary result is the full official test. The original QASPER paper's experimental baseline (33.63 Answer F1) concerned text-answerable questions, so full-test comparisons must be qualified. V5 also reports official text-evidence-only scoring on all questions and a conservative diagnostic subset excluding any question with any FLOAT SELECTED annotation. The diagnostic subset is not claimed to be the exact published subset. Do not claim a state-of-the-art result based on these scores alone.

Original paper: https://arxiv.org/abs/2105.03011
Original evaluator: https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py

## Local checks

```powershell
python -m unittest discover -s tests -p test_scientific_benchmark_v5.py -v
```

The notebook's embedded source is identical to `scripts/scientific_benchmark_v5.py`. Local tests exercise sanitization, chunking and context policy, resume ZIP/expanded-folder recovery, prediction assembly and paired intervals. Local checks do not run CUDA, download the official archive, or generate official model outputs.

