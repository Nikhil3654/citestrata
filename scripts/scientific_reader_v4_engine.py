"""V4 training engine, derived from the verified V1 GPU reader. """
import argparse


import hashlib


import json


import math


import os


import re


import string


import time


import zipfile


from collections import Counter, defaultdict


from contextlib import nullcontext


from pathlib import Path


import numpy as np


MODEL = "Qwen/Qwen3-4B"


REV = "1cfa9a7208912126459214e8b04321603b3df60c"


QASPER = "91bc63e221475d59a6e17e4299fbfc5a919d7c7a"


BENCH = {
    "benchmark.jsonl": "c9d365e18f743e050694d877775812d065d8f29b327ed456be0c294950a09325",
    "references.jsonl": "64085f01ff68fff323604e5d0e44dd4bf038daf50b53144204b8db8dceb8dc61",
}


TRAIN_FILES = ("manifest.json", "train.jsonl", "validation.jsonl")


SEED = 42


RANK = 16


ALPHA = 32


LR = 3e-5


EPOCHS = 2


EOS = 151645


PAD = 151643


MAX_NEW = 256


TRAIN_WIDTHS = (1024, 2048, 3072)


EVAL_WIDTHS = (2048, 4608)


ANSWER_WIDTH = 400


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parse_lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def prompt_text(messages):
    # Exact non-thinking Qwen3 two-message chat template. Never stringify an entire dataset row.
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected system and user messages only")
    return (
        "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def tokenize_data(data, prompts, tokenizer):
    result = {}
    for key, rows in {**data, "benchmark": prompts}.items():
        dev = key == "benchmark"
        texts = [prompt_text(r["messages"] if dev else r["messages"][:2]) for r in rows]
        prefixes = tokenizer.encode_batch(texts, add_special_tokens=False)
        answers = (
            None
            if dev
            else tokenizer.encode_batch(
                [r["answer"] for r in rows], add_special_tokens=False
            )
        )
        result[key] = []
        for i, p in enumerate(prefixes):
            y = [] if dev else answers[i].ids + [EOS]
            n = len(p.ids) + len(y)
            limits = EVAL_WIDTHS if dev else TRAIN_WIDTHS
            if n > limits[-1] or len(y) > ANSWER_WIDTH:
                raise ValueError(
                    f"{key} row {i} requires {n} tokens, target {len(y)}. Increase the budgets before training."
                )
            result[key].append((next(b for b in limits if n <= b), p.ids, y, i))
        print(
            key,
            "bucket sizes",
            dict(Counter(t[0] for t in result[key])),
            "longest",
            max(len(p) + len(y) for _, p, y, _ in result[key]),
            flush=True,
        )
    return result


def batches(rows, size, epoch=None):
    rng = np.random.default_rng(SEED + (epoch or 0))
    by_width = defaultdict(list)
    for r in rows:
        by_width[r[0]].append(r)
    plan = []
    for width, group in sorted(by_width.items()):
        if epoch is not None:
            rng.shuffle(group)
        plan.extend(group[i : i + size] for i in range(0, len(group), size))
    if epoch is not None:
        rng.shuffle(plan)
    return plan


def schedule(step, total):
    warm = max(1, round(total * 0.05))
    t = max(step - warm, 0) / max(1, total - warm)
    return np.float32(LR * min(1, step / warm) * (0.55 + 0.45 * math.cos(math.pi * t)))


def write_bytes(path, raw):
    temp = path.with_suffix(".partial")
    temp.write_bytes(raw)
    os.replace(temp, path)


def record(path, data):
    write_bytes(path, json.dumps(data, indent=2, allow_nan=False).encode())


def clean(text):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return ""
    text = text.strip()
    return "Unanswerable" if re.fullmatch(r"unanswerable[.!]?", text, re.I) else text


def norm(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1(prediction, reference):
    p, r = norm(prediction).split(), norm(reference).split()
    common = sum((Counter(p) & Counter(r)).values())
    return 2 * common / (len(p) + len(r)) if common else 0.0


def score(rows, labels):
    refs = {r["question_id"]: r for r in labels}
    if len(refs) != len(labels) or set(refs) != set(rows):
        raise ValueError("Unpaired reference IDs")
    scored = []
    for qid in sorted(rows):
        answer = rows[qid]["answer"]
        gold = refs[qid]["references"]
        types = {r["type"] for r in gold}
        category = next(iter(types)) if len(types) == 1 else "mixed"
        abstain = norm(answer) == "unanswerable"
        scored.append(
            dict(
                question_id=qid,
                paper_id=refs[qid]["paper_id"],
                type=category,
                answer=answer,
                answer_f1=max(f1(answer, r["answer"]) for r in gold),
                exact_match=any(norm(answer) == norm(r["answer"]) for r in gold),
                false_abstention=abstain and "none" not in types,
                missed_abstention=not abstain and types == {"none"},
                determinate="none" not in types or types == {"none"},
                hit_token_limit=rows[qid]["hit_token_limit"],
            )
        )

    def pct(key, values):
        return 100 * sum(r[key] for r in values) / len(values)

    determinate = [r for r in scored if r["determinate"]]
    false = sum(r["false_abstention"] for r in scored)
    missed = sum(r["missed_abstention"] for r in scored)
    stats = dict(
        questions=len(scored),
        answer_f1=pct("answer_f1", scored),
        exact_match=pct("exact_match", scored),
        false_abstentions=false,
        missed_abstentions=missed,
        answerability_accuracy=100 * (1 - (false + missed) / len(determinate))
        if determinate
        else None,
        empty_predictions=sum(not r["answer"] for r in scored),
        token_limit_count=sum(r["hit_token_limit"] for r in scored),
        by_type={},
    )
    for kind in sorted({r["type"] for r in scored}):
        subset = [r for r in scored if r["type"] == kind]
        stats["by_type"][kind] = dict(n=len(subset), answer_f1=pct("answer_f1", subset))
    return stats, scored


def paired(before, after):
    def index(rows):
        return {(r["paper_id"], r["question_id"]): r["answer_f1"] for r in rows}

    a, b = index(before), index(after)
    if a.keys() != b.keys() or len(a) != len(before) or len(b) != len(after) or not a:
        raise ValueError("Expected unique, paired predictions")
    grouped = defaultdict(list)
    for key in sorted(a):
        grouped[key[0]].append(100 * (b[key] - a[key]))
    total = np.array([sum(g) for g in grouped.values()])
    n = np.array([len(g) for g in grouped.values()])
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(n), size=(4000, len(n)))
    lo, hi = np.quantile(total[ix].sum(1) / n[ix].sum(1), [0.025, 0.975])
    return dict(
        delta_pp=float(total.sum() / n.sum()),
        low_pp=float(lo),
        high_pp=float(hi),
        draws=4000,
        seed=SEED,
        papers=len(n),
    )


GLOBAL_BATCH = 8


def plan_epoch(rows, epoch):
    # All ranks use the same deterministic plan; each example is used once per epoch.
    return batches(rows, GLOBAL_BATCH, epoch=epoch)


def rank_microbatches(group, rank, world):
    if not group or GLOBAL_BATCH % world:
        raise ValueError("Invalid batch or GPU count")
    for k in range(rank, GLOBAL_BATCH, world):
        # Every rank participates in each backward pass. Dummy rows have zero weight.
        yield (group[k], 1) if k < len(group) else (group[0], 0)


def prepare_snapshot(local_model=None, weights=False):
    from huggingface_hub import snapshot_download

    if local_model:
        return Path(local_model)
    patterns = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ]
    if weights:
        patterns += ["model-*.safetensors"]
    return Path(
        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=patterns,
            max_workers=4,
            cache_dir="/tmp/paperlens-hf",
        )
    )


def save_atomic_torch(path, obj):
    import torch

    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def adapter_state(model):
    from peft import get_peft_model_state_dict

    return {
        k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
    }


def load_adapter(model, state):
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys:
        raise ValueError(f"Unexpected adapter tensors: {result.unexpected_keys}")
    actual = adapter_state(model)
    if set(actual) != set(state):
        raise ValueError("Adapter tensor names differ")
    import torch

    if any(not torch.equal(actual[k], v) for k, v in state.items()):
        raise ValueError("Adapter tensor load did not reproduce the checkpoint")


def save_progress(out, model, optim, scaler, best, meta):
    save_atomic_torch(
        out / "reader_checkpoint.pt",
        dict(
            adapter=adapter_state(model),
            optimizer=optim.state_dict(),
            scaler=scaler.state_dict(),
            best=best,
            meta=meta,
        ),
    )
    record(out / "progress.json", meta)


def export_adapter(out, model, best):
    from safetensors.torch import save

    config = model.peft_config["default"].to_dict()
    # Use the actual immutable source when loading on another device.
    config["base_model_name_or_path"] = MODEL
    config["revision"] = REV
    config["inference_mode"] = True

    def default(value):
        if isinstance(value, set):
            return sorted(value)
        raise TypeError(type(value))

    tmp = out / "reader_adapter.partial"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("adapter_config.json", json.dumps(config, default=default, indent=2))
        z.writestr(
            "adapter_model.safetensors",
            save(
                {k: v.contiguous() for k, v in best.items()}, metadata={"format": "pt"}
            ),
        )
    os.replace(tmp, out / "reader_adapter.zip")


def load_reader(folder, rank, dtype):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(folder),
        local_files_only=True,
        quantization_config=quant,
        torch_dtype=dtype,
        device_map={"": rank},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=RANK,
            lora_alpha=ALPHA,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    return model


def answer_loss(model, row, device, dtype):
    import torch
    import torch.nn.functional as F

    _, prefix, target, _ = row
    ids = torch.tensor([prefix + target], dtype=torch.long, device=device)
    targets = torch.tensor(target, dtype=torch.long, device=device)
    # For Qwen3, request only the assistant prediction positions, avoiding the
    # large full-vocabulary projection over the entire research-paper context.
    with torch.autocast("cuda", dtype=dtype):
        out = model(input_ids=ids, use_cache=False, logits_to_keep=len(target) + 1)
        logits = out.logits[0, :-1].float()
        loss = F.cross_entropy(logits, targets)
    return loss


def distributed_sum(value, device):
    import torch
    import torch.distributed as dist

    t = torch.tensor(value, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.cpu().tolist()


def barrier():
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()


def validate(model, rows, rank, world, device, dtype):
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for row in rows[rank::world]:
            total += float(answer_loss(model, row, device, dtype))
            n += 1
    total, n = distributed_sum([total, n], device)
    model.train()
    if n != len(rows) or not math.isfinite(total):
        raise ValueError("Invalid validation loss")
    return total / n


def train(args, model, data, signature, out, resume, rank, world, dtype, device):
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    wrapper = (
        DDP(
            model,
            device_ids=[rank],
            output_device=rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        if world > 1
        else model
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    per_epoch = len(plan_epoch(data["train"], 0))
    total = per_epoch * EPOCHS
    meta = dict(
        signature=signature,
        step=0,
        epochs=[],
        best_epoch=None,
        best_loss=None,
        running_nll=0.0,
        running_n=0,
        total_steps=total,
        steps_per_epoch=per_epoch,
    )
    best = None
    if resume:
        ck = torch.load(resume, weights_only=True, map_location="cpu")
        meta = ck["meta"]
        if meta["signature"] != signature:
            raise ValueError(
                "Checkpoint differs in data, source, device count or settings"
            )
        load_adapter(model, ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        best = ck["best"]
        del ck
        if rank == 0:
            print("Resuming step", meta["step"], flush=True)
    else:
        # Include the starting epoch-one adapter as a candidate (epoch 0).
        initial = validate(model, data["validation"], rank, world, device, dtype)
        best = adapter_state(model)
        meta.update(best_epoch=0, best_loss=initial, initial_validation_nll=initial)
        if rank == 0:
            save_progress(out, model, opt, scaler, best, meta)
            export_adapter(out, model, best)
            print("Initial validation NLL",initial,flush=True)
        barrier()
    starting = adapter_state(model) if meta["step"]==0 else None
    epoch0 = len(meta["epochs"])
    if not (
        0 <= epoch0 <= EPOCHS
        and epoch0 * per_epoch <= meta["step"] <= min(total, (epoch0 + 1) * per_epoch)
    ):
        raise ValueError("Checkpoint cursor invalid")
    if meta["step"] == total and epoch0 == EPOCHS:
        if rank == 0:
            save_progress(out, model, opt, scaler, best, meta)
            export_adapter(out, model, best)
        barrier()
        return best, meta
    model.train()
    start_time = time.monotonic()
    stop_epoch = min(EPOCHS, epoch0 + args.epoch_limit)
    for epoch in range(epoch0, stop_epoch):
        plan = plan_epoch(data["train"], epoch)
        for group in plan[meta["step"] - epoch * per_epoch :]:
            step = meta["step"] + 1
            for pg in opt.param_groups:
                pg["lr"] = float(schedule(step, total))
            for attempt in range(5):
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for i, (row, weight) in enumerate(
                    rank_microbatches(group, rank, world)
                ):
                    sync = i == GLOBAL_BATCH // world - 1
                    ctx = wrapper.no_sync() if world > 1 and not sync else nullcontext()
                    with ctx:
                        loss = answer_loss(wrapper, row, device, dtype)
                        scaler.scale(loss * (weight * world / len(group))).backward()
                    loss_sum += weight * float(loss.detach())
                scaler.unscale_(opt)
                norm_value = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                # DDP gradients are synchronized. Retry overflows with reduced loss scale.
                grad = float(norm_value)
                if math.isfinite(grad):
                    scaler.step(opt)
                    scaler.update()
                    break
                if not scaler.is_enabled():
                    raise FloatingPointError("Nonfinite BF16 gradients")
                scaler.update(new_scale=scaler.get_scale() / 2)
                if rank == 0:
                    print("FP16 overflow, retry", attempt + 1, flush=True)
            else:
                raise FloatingPointError(
                    "Repeated gradient overflow; previous checkpoint retained"
                )
            cost = distributed_sum([loss_sum], device)[0]
            if not math.isfinite(cost) or (step == 1 and grad == 0):
                raise FloatingPointError("Invalid update")
            meta["step"] = step
            meta["running_nll"] += cost
            meta["running_n"] += len(group)
            if rank == 0 and (step == 1 or step % 10 == 0):
                print(
                    f"step {step}/{total} | loss {cost / len(group):.4f} | grad {grad:.3f} | elapsed {(time.monotonic() - start_time) / 60:.1f}m",
                    flush=True,
                )
            if step == 1 or step % args.save_every == 0:
                if rank == 0:
                    # First real training step doubles as a smoke test.
                    if step == 1 and not any(
                        not torch.equal(v,starting[k])
                        for k, v in adapter_state(model).items()
                    ):
                        raise ValueError("No LoRA update")
                    save_progress(out, model, opt, scaler, best, meta)
                    if step == 1:
                        loaded = torch.load(
                            out / "reader_checkpoint.pt",
                            weights_only=True,
                            map_location="cpu",
                        )
                        if loaded["meta"]["step"] != 1 or any(
                            not torch.equal(v, loaded["adapter"][k])
                            for k, v in adapter_state(model).items()
                        ):
                            raise ValueError("Checkpoint round trip failed")
                        print("FIRST UPDATE PASSED | checkpoint verified", flush=True)
                barrier()
            if args.mode == "smoke":
                if rank == 0:
                    if not any(
                        torch.count_nonzero(v).item()
                        for k, v in adapter_state(model).items()
                        if "lora_B" in k
                    ):
                        raise ValueError("No LoRA update")
                    print(
                        "GPU SMOKE PASSED; adapter updated and checkpoint saved",
                        flush=True,
                    )
                return best, meta
            # Keep all ranks on the same stopping decision.
            elapsed = (
                distributed_sum([time.monotonic() - start_time], device)[0] / world
            )
            if args.max_minutes and elapsed / 60 >= args.max_minutes:
                if rank == 0:
                    save_progress(out, model, opt, scaler, best, meta)
                    if best is not None:
                        export_adapter(out, model, best)
                    print("Time budget reached; checkpoint saved.", flush=True)
                barrier()
                return best, meta
        if meta["running_n"] != len(data["train"]):
            raise ValueError("Incomplete epoch")
        val = validate(model, data["validation"], rank, world, device, dtype)
        metric = dict(
            epoch=epoch + 1,
            training_nll=meta["running_nll"] / meta["running_n"],
            validation_nll=val,
        )
        meta["epochs"].append(metric)
        meta.update(running_n=0, running_nll=0.0)
        if meta["best_loss"] is None or val < meta["best_loss"]:
            best = adapter_state(model)
            meta.update(best_epoch=epoch + 1, best_loss=val)
        if rank == 0:
            save_progress(out, model, opt, scaler, best, meta)
            export_adapter(out, model, best)
            print(metric, "| selected epoch", meta["best_epoch"], flush=True)
        barrier()
    return best, meta


def evaluate(
    args,
    model,
    encoded,
    prompts,
    labels,
    tokenizer,
    best,
    meta,
    out,
    rank,
    world,
    device,
    initial,
    baseline,
):
    import torch

    if len(meta["epochs"]) != EPOCHS or best is None:
        raise ValueError("Finish both planned epochs before development evaluation")
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    # Prediction files are separated by GPU. Write after each answer for safe resumption.
    fp = digest(
        json.dumps(meta, sort_keys=True).encode()
        + b"".join(best[k].numpy().tobytes() for k in sorted(best))
    )
    prior = (
        Path(args.resume).parent
        if args.resume and args.resume not in ("auto", "none")
        else None
    )
    existing = dict(frozen={}, tuned={})
    for folder in (prior, out):
        if folder is None:
            continue
        for path in folder.glob("predictions_rank*.json"):
            old = json.loads(path.read_text())
            if old["run"] != fp:
                raise ValueError("Prediction checkpoint belongs to another experiment")
            for name in existing:
                existing[name].update(old[name])
    path = out / f"predictions_rank{rank}.json"
    saved = dict(run=fp, frozen={}, tuned={})
    for name in ("frozen", "tuned"):
        load_adapter(model, initial if name=="frozen" else best)
        ctx = nullcontext()
        with (
            ctx,
            torch.inference_mode(),
            torch.autocast(
                "cuda",
                dtype=torch.bfloat16
                if "bfloat16" in meta["signature"]["precision"]
                else torch.float16,
            ),
        ):
            for _, p, _, i in encoded["benchmark"][rank::world]:
                qid = prompts[i]["question_id"]
                if qid in existing[name]:
                    saved[name][qid] = existing[name][qid]
                    continue
                ids = torch.tensor([p], device=device, dtype=torch.long)
                generated = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=MAX_NEW,
                    eos_token_id=[EOS, PAD],
                    pad_token_id=PAD,
                    use_cache=True,
                )
                toks = generated[0, len(p) :].tolist()
                stop = next(
                    (j for j, t in enumerate(toks) if t in (EOS, PAD)), len(toks)
                )
                answer = clean(tokenizer.decode(toks[:stop], skip_special_tokens=True))
                saved[name][qid] = dict(answer=answer, hit_token_limit=stop == MAX_NEW)
                record(path, saved)
                if len(saved[name]) % 10 == 0:
                    print("GPU", rank, name, len(saved[name]), flush=True)
        record(path, saved)
    barrier()
    if rank != 0:
        return
    combined = dict(frozen={}, tuned={})
    for g in range(world):
        partial = json.loads((out / f"predictions_rank{g}.json").read_text())
        if partial["run"] != fp:
            raise ValueError("Inconsistent evaluation state")
        for name in combined:
            if combined[name].keys() & partial[name].keys():
                raise ValueError("Duplicate prediction")
            combined[name].update(partial[name])
    gold = parse_lines(labels)
    report = dict(
        unit="percent",
        split="internal development",
        context="V3 MMR budget 2048, exact same prompts",
        strategy="V4 retrieval-conditioned reader; frozen = original trained epoch-one adapter",
        config=meta["signature"],
        selected_epoch=meta["best_epoch"],
        epochs=meta["epochs"],
    )
    details = {}
    for name in combined:
        report[name], details[name] = score(combined[name], gold)
    report["paired_answer_f1"] = paired(details["frozen"], details["tuned"])
    report["historical_v3_mmr"], historical_details = score(baseline, gold)
    report["paired_vs_historical"] = paired(historical_details, details["tuned"])
    report["baseline_parity"] = {
        "normalized_answer_agreement":sum(norm(baseline[q]["answer"])==norm(combined["frozen"][q]["answer"]) for q in baseline)/len(baseline),
        "f1_delta_pp":report["frozen"]["answer_f1"]-report["historical_v3_mmr"]["answer_f1"],
    }
    report["baseline_parity"]["passed"] = report["baseline_parity"]["normalized_answer_agreement"] >= .95 and abs(report["baseline_parity"]["f1_delta_pp"])<=.5
    details["historical_v3_mmr"]=historical_details
    record(out / "predictions.json", combined)
    record(out / "scores.json", details)
    record(out / "summary.json", report)
    tmp = out / "results.partial"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in [
            "predictions.json",
            "scores.json",
            "summary.json",
            "progress.json",
            "runtime.json",
            "reader_adapter.zip",
        ]:
            z.write(out / n, n)
    os.replace(tmp, out / ("scientific_reader_v4_"+meta["signature"]["arm"]+"_results.zip"))
    print(json.dumps(report, indent=2), flush=True)

