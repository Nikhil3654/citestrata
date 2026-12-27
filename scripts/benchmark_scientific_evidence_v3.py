"""PaperLens V3: controlled, inference-only context selection on internal development.

The selector receives only the question, paper-local chunks and cached reranker
scores. Reference answers/evidence are confined to preflight/reporting.
Run as a standalone script. No PaperLens package or training checkpoint needed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import string
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

MODEL = "Qwen/Qwen3-4B"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
RANK, ALPHA, EOS, PAD, SEED = 16, 32, 151645, 151643, 42
MAX_NEW = 256
PROMPT_LIMIT = 4608
FIXED_BUDGET = 2048
MANIFEST = "evidence_v3_manifest.json"
MANIFEST_SHA = "4e387a69db37440aac0cb172515ec36b80b9370295e4b4357f9f02779e98d810"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
ARM_NAMES = ("original", "unique5", "unique10", "ranked_budget", "adjacent_budget",
             "section_budget", "mmr_budget", "hierarchical_budget", "adaptive_hierarchical")
CONTROLLED_ARMS = ARM_NAMES[3:8]
SEP = "\n\nEvidence:\n"
FILES = {
    "benchmark.jsonl", "references.jsonl", "baseline.json", "baseline_summary.json",
    "candidate_pools.jsonl", "qwen4b_scores.jsonl", "qwen4b_config.json",
    "retrieval_run.json", "retrieval_parity.json", "adapter_config.json",
    "adapter_model.safetensors", "refinement_summary.json",
    "refinement_predictions.json", "evidence_references.jsonl",
}
STOP = set("the a an of to in for on and or is are was were by as with this that these those it from be at which what how do does did".split())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def row_index(path):
    rows = [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]
    result = {r["question_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate question IDs: {path}")
    return result


def validate_manifest(raw):
    if digest(raw) != MANIFEST_SHA:
        raise ValueError("Not the exact supplied Evidence V3 manifest")
    m = json.loads(raw)
    if set(m["files"]) != FILES:
        raise ValueError("Unexpected V3 input member set")
    if (m["model"], m["revision"], m["selected_epoch"], m["tokenizer_sha256"]) != (MODEL, REV, 1, TOKENIZER_SHA):
        raise ValueError("Reader provenance differs")
    return m


def check_file(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"] or fingerprint(path) != meta["sha256"]:
        raise ValueError(f"Missing or different input: {path.name}")


def verify_folder(folder):
    folder = Path(folder)
    m = validate_manifest((folder / MANIFEST).read_bytes())
    for name, meta in m["files"].items():
        check_file(folder / name, meta)
    return m


def stage_input(root, override, target):
    """Accept ZIP or fully extracted flat data, including arbitrary wrapper folders."""
    target = Path(target)
    roots = [Path(override)] if override else [target, Path(root), Path("/kaggle/working")]
    candidates = []
    for r in roots:
        if r.is_file():
            candidates.append(r)
        elif r.is_dir():
            if (r / MANIFEST).is_file():
                candidates.append(r)
            candidates.extend(p.parent for p in r.rglob(MANIFEST))
            candidates.extend(r.rglob("*.zip"))
    errors = []
    for p in dict.fromkeys(candidates):
        try:
            if p.is_dir():
                m = verify_folder(p)
                if p.resolve() != target.resolve():
                    target.mkdir(parents=True, exist_ok=True)
                    for name in [MANIFEST, *m["files"]]:
                        shutil.copyfile(p / name, target / name)
            else:
                with zipfile.ZipFile(p) as z:
                    names = z.namelist()
                    matches = [n for n in names if n.split("/")[-1] == MANIFEST]
                    if not matches:
                        continue
                    if len(matches) != 1:
                        raise ValueError("Duplicate manifests in ZIP")
                    name = matches[0]
                    if z.getinfo(name).file_size > 100_000:
                        raise ValueError("Unexpected manifest size")
                    raw = z.read(name)
                    m = validate_manifest(raw)
                    prefix = name[:-len(MANIFEST)]
                    target.mkdir(parents=True, exist_ok=True)
                    for n, meta in m["files"].items():
                        member = prefix + n
                        if names.count(member) != 1 or z.getinfo(member).file_size != meta["size"]:
                            raise ValueError(f"Unexpected ZIP member {n}")
                        with z.open(member) as source, (target / n).open("wb") as dest:
                            shutil.copyfileobj(source, dest)
                        check_file(target / n, meta)
                    (target / MANIFEST).write_bytes(raw)
            verify_folder(target)
            print("Verified exact V3 bundle:", p, flush=True)
            return target
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
            errors.append(f"{p}: {e}")
    mount = Path(root)
    print("Mount entries:", [str(p) for p in mount.iterdir()] if mount.is_dir() else "missing")
    if mount.is_dir():
        print("Visible file sample:", [str(p) for p in list(x for x in mount.rglob("*") if x.is_file())[:30]])
    raise FileNotFoundError("Attach the supplied private PaperLens_Evidence_V3_Inputs.zip, "
                            "or set INPUT_BUNDLE to its mounted ZIP/folder. "
                            "No model weights downloaded. " + "; ".join(errors[:8]))


def white(s):
    return " ".join(s.split())


def question_prefix(messages):
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected original two-message prompt")
    q, sep, _ = messages[1]["content"].partition(SEP)
    if not q.startswith("Question: ") or not sep:
        raise ValueError("Unexpected benchmark question format")
    return q


def read_data(folder):
    folder = Path(folder)
    verify_folder(folder)
    pools = row_index(folder / "candidate_pools.jsonl")
    ranks = row_index(folder / "qwen4b_scores.jsonl")
    bench = row_index(folder / "benchmark.jsonl")
    refs = row_index(folder / "references.jsonl")
    evidence = row_index(folder / "evidence_references.jsonl")
    baseline = load(folder / "baseline.json")
    prior = load(folder / "refinement_predictions.json")
    cfg = load(folder / "qwen4b_config.json")
    run = load(folder / "retrieval_run.json")
    parity = load(folder / "retrieval_parity.json")
    meta = load(folder / "baseline_summary.json")
    if len(bench) != 253 or len({r["paper_id"] for r in bench.values()}) != 88:
        raise ValueError("Wrong internal development split")
    if not (set(bench) == set(pools) == set(ranks) == set(refs) == set(evidence)
            == set(baseline["tuned"]) == set(baseline["frozen"]) == set(run["question_ids"])):
        raise ValueError("Question-set mismatch")
    if cfg["pool_sha256"] != fingerprint(folder / "candidate_pools.jsonl") or cfg["depth"] != 80 or cfg["methods"] != ["dense"]:
        raise ValueError("Wrong cached reranker score provenance")
    if cfg["identity"] != {"model": "Qwen/Qwen3-Reranker-4B", "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5"}:
        raise ValueError("Reranker identity changed")
    if run["smoke"] or run["dataset_revision"] != "91bc63e221475d59a6e17e4299fbfc5a919d7c7a":
        raise ValueError("Retrieval split provenance differs")
    for d in ("20", "40"):
        if parity["candidate_parity"][d]["same_order"] != 253:
            raise ValueError("V2 baseline candidate parity failed")
    if meta["selected_epoch"] != 1 or meta["config"]["model"] != MODEL or meta["config"]["revision"] != REV:
        raise ValueError("Wrong trained reader")
    a = load(folder / "adapter_config.json")
    if (a["base_model_name_or_path"], a["revision"], a["r"], a["lora_alpha"], set(a["target_modules"])) != (MODEL, REV, RANK, ALPHA, {"q_proj", "v_proj"}):
        raise ValueError("Wrong adapter")
    for q, row in pools.items():
        p = row["paper_id"]
        if not p == bench[q]["paper_id"] == refs[q]["paper_id"] == evidence[q]["paper_id"]:
            raise ValueError(f"Cross-paper question identity {q}")
        if white(question_prefix(bench[q]["messages"])[len("Question: "):]) != white(row["question"]):
            raise ValueError(f"Question text mismatch {q}")
        ids = {c["chunk_id"] for c in row["chunks"]}
        if len(ids) != len(row["chunks"]) or not ids or any(c["paper_id"] != p for c in row["chunks"]):
            raise ValueError(f"Cross-paper/duplicate chunks {q}")
        if set(row["orders"]) != {"dense", "section_dense", "hybrid"} or any(
                set(order) != ids or len(order) != len(ids) for order in row["orders"].values()):
            raise ValueError(f"Invalid candidate order {q}")
        scores = ranks[q]["scores"]
        if set(scores) != set(row["orders"]["dense"][:80]) or not all(math.isfinite(v) for v in scores.values()):
            raise ValueError(f"Incomplete cached reranking {q}")
        if len(evidence[q]["evidence"]) != len(refs[q]["references"]):
            raise ValueError(f"Annotator mismatch {q}")
    if sum(any(any("FLOAT SELECTED" not in e for e in g) for g in r["evidence"]) for r in evidence.values()) != 198:
        raise ValueError("Wrong evidence-eligible split")
    historical = load(folder / "refinement_summary.json")
    for arm in ("frozen", "tuned", "naive_fallback", "abstention_review", "evidence_gated_fallback"):
        report, _ = score(prior[arm], list(refs.values()))
        if report != historical["metrics"][arm]:
            raise ValueError(f"Historical scoring parity failed: {arm}")
    if baseline["tuned"] != prior["tuned"] or baseline["frozen"] != prior["frozen"]:
        raise ValueError("Historical tuned predictions differ")
    print("Preflight: 253 questions, 88 papers, 198 text-gold; exact epoch-1 adapter and V2 scores. "
          "Historical scores reproduced.", flush=True)
    return pools, ranks, bench, refs, evidence, prior


def words(s):
    return set(re.findall(r"\w+(?:[-.]\w+)*", s.lower())) - STOP


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def paragraphs(row, scores):
    """Collapse chunks into whole paper-local paragraphs; best scored chunk wins."""
    chunks = {c["chunk_id"]: c for c in row["chunks"]}
    by_id = {}
    for c in row["chunks"]:
        pid = c["paragraph_id"]
        info = {"paragraph_id": pid, "section": int(c["section_index"]),
                "position": int(c["paragraph_index"]), "section_name": c["section_name"],
                "text": c["original_paragraph"]}
        if pid in by_id and by_id[pid] != info:
            raise ValueError("Inconsistent paragraph metadata")
        by_id[pid] = info
    ranked = list(dict.fromkeys(chunks[c]["paragraph_id"] for c in
                 sorted(row["orders"]["dense"][:80], key=lambda c: -scores[c])))
    return by_id, ranked


def diversity_order(candidates, relevance, tokens, weight=0.25):
    """Lexical MMR proxy; relevance is rank-normalized, not raw model logits."""
    remaining = list(candidates)
    out = []
    redundancy = dict.fromkeys(remaining, 0.0)
    while remaining:
        best = max(remaining, key=lambda p: (1-weight)*relevance[p] - weight*redundancy[p])
        out.append(best)
        remaining.remove(best)
        for p in remaining:
            redundancy[p] = max(redundancy[p], jaccard(tokens[p], tokens[best]))
    return out


def policy_orders(by_id, ranked):
    # Fixed unsupervised parameters set before answer inference.
    rel = {p: 1/math.log2(i+2) for i, p in enumerate(ranked)}
    seeds = ranked[:3]
    adjacent = {}
    for p in seeds:
        seed = by_id[p]
        for q, item in by_id.items():
            if item["section"] == seed["section"] and abs(item["position"]-seed["position"]) == 1:
                adjacent[q] = max(adjacent.get(q, 0), rel[p]*0.65)
    # Interleave the top anchors with at most one same-section neighbor each.
    adj = []
    for p in seeds:
        adj.append(p)
        seed = by_id[p]
        neighbors = [q for q in adjacent if by_id[q]["section"] == seed["section"] and
                     abs(by_id[q]["position"]-seed["position"]) == 1 and q not in seeds]
        if neighbors:
            adj.append(max(neighbors, key=lambda q: (rel.get(q, 0), -by_id[q]["position"])))
    adj = list(dict.fromkeys(adj + ranked))
    # Strongest three ranked paragraph scores per section supply a section prior.
    sections = defaultdict(list)
    for p in ranked:
        sections[by_id[p]["section"]].append(rel[p])
    section_strength = {i: sum(v[:3])/3 for i, v in sections.items()}
    mx = max(section_strength.values())
    section_strength = {i: v/mx for i, v in section_strength.items()}
    section_rel = {p: 0.75*rel[p]+0.25*section_strength[by_id[p]["section"]] for p in ranked}
    section = sorted(ranked, key=lambda p: -section_rel[p])
    tokens = {p: words(r["text"]) for p, r in by_id.items()}
    # Keep the original high-relevance pool and add local neighbors, even if
    # they were outside dense top-80. They get a proxy, never invented logits.
    combined = list(dict.fromkeys(ranked+list(adjacent)))
    combined_rel = {p: 0.65*max(rel.get(p, 0), adjacent.get(p, 0))+
                    0.20*section_strength.get(by_id[p]["section"], 0)+
                    0.15*adjacent.get(p, 0) for p in combined}
    return {"ranked_budget": ranked, "adjacent_budget": adj,
            "section_budget": section, "mmr_budget": diversity_order(ranked, rel, tokens),
            "hierarchical_budget": diversity_order(combined, combined_rel, tokens)}


def adaptive_budget(question):
    # Question-only heuristic: does not use gold answer type, expert labels, or outcomes.
    complex_question = bool(re.search(r"\b(and|why|how|compare|difference|differences|describe|explain|both|which factors)\b", question.lower()))
    return 3072 if complex_question or len(question.split()) >= 16 else 1536


def render(benchmark_messages, items):
    q = question_prefix(benchmark_messages)
    passages = "\n\n".join(f"[{i}] {item['text']}" for i, item in enumerate(items, 1))
    return [benchmark_messages[0], {"role": "user", "content": q+SEP+passages}]


def group_order(items):
    """Order selected sections by first relevance appearance; within section paper order."""
    sections = dict.fromkeys(x["section"] for x in items)
    return [x for sec in sections for x in sorted(
        (r for r in items if r["section"] == sec), key=lambda r: r["position"])]


def fit(order, by_id, messages, token_count, cap, max_passages=10, grouped=False):
    """Greedy whole-paragraph packing using actual rendered prompt token counts.
    Never silently truncate text or claim partial paragraphs as full evidence.
    """
    chosen = []
    seen_text = set()
    for p in order:
        item = by_id[p]
        normalized = white(item["text"])
        if not normalized or normalized in seen_text:
            continue
        trial = chosen + [item]
        if grouped:
            trial = group_order(trial)
        if token_count(render(messages, trial)) <= cap:
            chosen.append(item)
            seen_text.add(normalized)
        if len(chosen) == max_passages:
            break
    if grouped:
        chosen = group_order(chosen)
    rendered = render(messages, chosen)
    n = token_count(rendered)
    if n > cap:
        raise ValueError("Prompt header exceeds budget")
    return {"messages": rendered, "paragraphs": chosen, "prompt_tokens": n, "token_cap": cap,
            "complete_paragraphs": len(chosen)}


def historical_context(messages, by_id, token_count):
    """Keep exact reader baseline, including any partial paragraphs.
    Match only complete whitespace-equivalent source paragraphs for evidence scoring.
    """
    raw = messages[1]["content"].split(SEP, 1)[1]
    parts = re.split(r"(?:^|\n\n)\[\d+\] ", raw)
    if raw and parts[0]:
        raise ValueError("Could not parse the numbered original context")
    lookup = defaultdict(list)
    for item in by_id.values():
        lookup[white(item["text"])].append(item)
    items = []
    complete = 0
    for part in parts[1:]:
        matches = lookup.get(white(part), [])
        if matches:
            item = dict(matches[0])
            if len(matches) > 1:
                item["paragraph_id"] = None
            complete += 1
        else:
            item = {"paragraph_id": None, "section": None, "position": None,
                    "section_name": None, "text": part}  # not equated with full source
        items.append(item)
    n = token_count(messages)
    if n > PROMPT_LIMIT:
        raise ValueError("Original prompt exceeds frozen generation limit")
    return {"messages": messages, "paragraphs": items, "prompt_tokens": n,
            "token_cap": PROMPT_LIMIT, "complete_paragraphs": complete}


def contexts_for(row, scores, messages, count):
    by_id, ranked = paragraphs(row, scores)
    orders = policy_orders(by_id, ranked)
    contexts = {"original": historical_context(messages, by_id, count)}
    for k in (5, 10):
        contexts[f"unique{k}"] = fit(ranked[:k], by_id, messages, count, PROMPT_LIMIT, k)
    for name in CONTROLLED_ARMS:
        contexts[name] = fit(orders[name], by_id, messages, count, FIXED_BUDGET,
                             grouped=name == "hierarchical_budget")
    contexts["adaptive_hierarchical"] = fit(orders["hierarchical_budget"], by_id, messages,
                                          count, adaptive_budget(row["question"]), grouped=True)
    for name, ctx in contexts.items():
        ctx["prompt_sha"] = digest(prompt_text(ctx["messages"]).encode())
        ctx["outside_ranked_pool"] = sum(
            p["paragraph_id"] is not None and p["paragraph_id"] not in ranked for p in ctx["paragraphs"])
        if name != "original":
            ids = [p["paragraph_id"] for p in ctx["paragraphs"]]
            if len(ids) != len(set(ids)) or not set(ids) <= set(by_id):
                raise ValueError("Invalid context paragraph IDs")
    return contexts


def paragraph_f1(prediction, gold):
    if not prediction and not gold:
        return 1.0
    common = len(set(prediction).intersection(gold))
    if not common:
        return 0.0
    return 2*common/(len(prediction)+len(gold))


def evidence_metrics(paragraphs, groups):
    pred = [p["text"] for p in paragraphs]
    text = [[p for p in g if "FLOAT SELECTED" not in p] for g in groups]
    nonempty = [g for g in text if g]
    recall = max((len(set(pred).intersection(g))/len(g) for g in nonempty), default=0)
    return {"evidence_f1": max(paragraph_f1(pred, g) for g in groups),
            "text_evidence_f1": max(paragraph_f1(pred, g) for g in text),
            "text_recall": recall, "text_hit": bool(recall), "has_text_gold": bool(nonempty)}


def evidence_summary(rows):
    eligible = [r for r in rows if r["has_text_gold"]]
    def avg(k, group):
        return 100*mean(r[k] for r in group) if group else None
    return {"evidence_f1": avg("evidence_f1", rows), "text_evidence_f1": avg("text_evidence_f1", rows),
            "text_gold_f1": avg("text_evidence_f1", eligible), "text_recall": avg("text_recall", eligible),
            "text_hit": avg("text_hit", eligible), "text_gold_questions": len(eligible)}


# Exact reader protocol helpers copied from the previously validated GPU experiment.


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
    import numpy as np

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


def tokenizer_from(folder):
    from tokenizers import Tokenizer
    path = Path(folder) / "tokenizer.json"
    if fingerprint(path) != TOKENIZER_SHA:
        raise ValueError("Wrong pinned tokenizer bytes")
    tok = Tokenizer.from_file(str(path))
    if tok.token_to_id("<|im_end|>") != EOS or tok.token_to_id("<|endoftext|>") != PAD:
        raise ValueError("Wrong tokenizer special IDs")
    return tok


def config_check(folder, weights=False):
    folder = Path(folder)
    cfg = load(folder / "config.json")
    if (cfg["model_type"], cfg["hidden_size"], cfg["num_hidden_layers"]) != ("qwen3", 2560, 36):
        raise ValueError("Wrong Qwen3 model config")
    if weights:
        index = load(folder / "model.safetensors.index.json")
        for name in set(index["weight_map"].values()):
            if Path(name).name != name or not (folder / name).is_file():
                raise ValueError("Incomplete model shard: "+name)


def ids_for(bench, smoke):
    ids = sorted(bench)
    if smoke:
        ids = sorted(sorted(ids, key=lambda q: digest(("v3-smoke:"+q).encode()))[:8])
    return ids


def prepared_stamp(args, ids):
    return {"manifest": MANIFEST_SHA, "source": fingerprint(__file__), "tokenizer": TOKENIZER_SHA,
            "scope": "smoke" if args.smoke else "internal development",
            "ids": ids, "arms": list(ARM_NAMES), "max_new": MAX_NEW, "fixed_budget": FIXED_BUDGET}


def preflight(args):
    folder = stage_input(args.root, args.bundle, args.data)
    read_data(folder)
    print("All required inputs present. No model weights or checkpoint required.")


def context_profile(contexts, evidence):
    report = {}
    for name in ARM_NAMES:
        rs = [ct[name] for ct in contexts.values()]
        er = [evidence_metrics(c[name]["paragraphs"], evidence[q]["evidence"])
              for q, c in contexts.items()]
        report[name] = {**evidence_summary(er), "mean_passages": mean(len(r["paragraphs"]) for r in rs),
                        "mean_prompt_tokens": mean(r["prompt_tokens"] for r in rs),
                        "max_prompt_tokens": max(r["prompt_tokens"] for r in rs),
                        "mean_token_cap": mean(r["token_cap"] for r in rs),
                        "empty_contexts": sum(not r["paragraphs"] for r in rs),
                        "mean_outside_ranked_pool": mean(r["outside_ranked_pool"] for r in rs),
                        "complete_paragraph_rate": (sum(r["complete_paragraphs"] for r in rs)/
                            max(1,sum(len(r["paragraphs"]) for r in rs)))}
    return report


def prepare(args):
    pools, ranks, bench, _, evidence, _ = read_data(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = ids_for(bench, args.smoke)
    stamp = prepared_stamp(args, ids)
    path, meta = out/"contexts.json", out/"contexts_meta.json"
    if path.is_file() and meta.is_file():
        old = load(meta)
        if old != {**stamp, "contexts_sha": fingerprint(path)}:
            raise ValueError("Prepared context cache changed. Use a new output directory.")
        contexts = load(path)
    else:
        folder = prepare_snapshot(args.local_model, weights=False)
        config_check(folder)
        tok = tokenizer_from(folder)
        def count(messages):
            return len(tok.encode(prompt_text(messages), add_special_tokens=False).ids)
        contexts = {}
        for i,q in enumerate(ids, 1):
            contexts[q] = contexts_for(pools[q], ranks[q]["scores"], bench[q]["messages"], count)
            if i%25 == 0 or i == len(ids):
                print("Contexts prepared", i, "/", len(ids), flush=True)
        record(path, contexts)
        record(meta, {**stamp, "contexts_sha": fingerprint(path)})
    # Evaluation of completed contexts only; no scoring informs policy selection.
    report = context_profile(contexts, evidence)
    record(out/"context_profile.json", report)
    for arm, row in report.items():
        print(arm, "passages", round(row["mean_passages"],2), "prompt tokens", round(row["mean_prompt_tokens"]),
              "evidence F1", round(row["evidence_f1"],2), "text recall", round(row["text_recall"],2) if row["text_recall"] is not None else None)
    unique = sum(len({c["prompt_sha"] for c in cs.values()}) for cs in contexts.values())
    print(f"{unique} distinct prompts over {len(ids)*len(ARM_NAMES)} policy/question pairs; "
          "identical prompts share one deterministic generation.", flush=True)
    return contexts


def runtime_info():
    import torch
    import importlib.metadata as md
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device accessible. Stop before downloading weights.")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            **{name: md.version(name) for name in ("transformers", "peft", "bitsandbytes", "tokenizers", "accelerate", "safetensors")}}


def load_prepared(args):
    out = Path(args.out)
    contexts = load(out/"contexts.json")
    meta = load(out/"contexts_meta.json")
    ids = ids_for(row_index(Path(args.data)/"benchmark.jsonl"), args.smoke)
    if meta != {**prepared_stamp(args, ids), "contexts_sha": fingerprint(out/"contexts.json")}:
        raise ValueError("Prepared contexts differ from this run")
    if set(contexts) != set(ids) or any(set(c) != set(ARM_NAMES) for c in contexts.values()):
        raise ValueError("Prepared arm/ID mismatch")
    return contexts, meta


def expected_keys(contexts, ids):
    return {q+":"+c["prompt_sha"] for q in ids for c in contexts[q].values()}


def worker(args):
    import torch
    from safetensors.torch import load_file
    out = Path(args.out)
    plan = load(out/"plan.json")
    contexts, meta = load_prepared(args)
    if plan["contexts"] != meta:
        raise ValueError("Run plan/context mismatch")
    rank = args.rank
    if not 0 <= rank < plan["world"]:
        raise ValueError("Invalid GPU rank")
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    folder = Path(args.local_model)
    tok = tokenizer_from(folder)
    verify_folder(args.data)
    model = load_reader(folder, rank, torch.float16)
    load_adapter(model, load_file(str(Path(args.data)/"adapter_model.safetensors"), device="cpu"))
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    path = out/f"worker_{rank}.json"
    sig = digest(json.dumps(plan, sort_keys=True).encode())
    cache = load(path) if path.is_file() else {"signature": sig, "items": {}}
    ids = plan["contexts"]["ids"][rank::plan["world"]]
    items = cache["items"]
    if cache["signature"] != sig or not set(items) <= expected_keys(contexts, ids):
        raise ValueError("Worker cache belongs to another run")
    device = torch.device("cuda", rank)
    for q in ids:
        for name in ARM_NAMES:
            c = contexts[q][name]
            prompt = prompt_text(c["messages"])
            sha = digest(prompt.encode())
            if sha != c["prompt_sha"]:
                raise ValueError("Changed prompt")
            key = q+":"+sha
            encoded = tok.encode(prompt, add_special_tokens=False).ids
            if len(encoded) != c["prompt_tokens"] or len(encoded) > c["token_cap"] or len(encoded)>PROMPT_LIMIT:
                raise ValueError("Context tokenizer/budget mismatch")
            if key in items:
                continue
            inp = torch.tensor([encoded], device=device, dtype=torch.long)
            torch.cuda.synchronize(device)
            start = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                generated = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                    do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=[EOS,PAD],
                    pad_token_id=PAD, use_cache=True)
            torch.cuda.synchronize(device)
            tokens = generated[0, len(encoded):].tolist()
            stop = next((j for j,t in enumerate(tokens) if t in (EOS,PAD)),len(tokens))
            answer = clean(tok.decode(tokens[:stop], skip_special_tokens=True))
            items[key] = {"answer":answer, "hit_token_limit":stop==MAX_NEW,
                          "prompt_tokens":len(encoded), "generated_tokens":stop,
                          "seconds":time.monotonic()-start}
            record(path, cache)
            if len(items)%20 == 0:
                print(f"GPU {rank} saved {len(items)} unique generations", flush=True)
    record(path, cache)
    print(f"GPU {rank} completed {len(items)} generations", flush=True)


def worker_items(out, plan):
    sig = digest(json.dumps(plan,sort_keys=True).encode())
    items = {}
    for rank in range(plan["world"]):
        path = Path(out)/f"worker_{rank}.json"
        cache = load(path)
        if cache["signature"] != sig or set(cache["items"]) & set(items):
            raise ValueError("Worker cache identity/duplication mismatch")
        items.update(cache["items"])
    return items


def aggregate(args):
    out = Path(args.out)
    contexts, meta = load_prepared(args)
    plan = load(out/"plan.json")
    if plan["contexts"] != meta:
        raise ValueError("Wrong evaluation plan")
    items = worker_items(out, plan)
    ids = meta["ids"]
    if set(items) != expected_keys(contexts, ids):
        raise ValueError("Not all generations completed; resume first")
    _, _, _, refs, evidence, historical = read_data(args.data)
    predictions = {}
    scores = {}
    report = {}
    profile = context_profile(contexts, evidence)
    record(out/"context_profile.json", profile)
    for name in ARM_NAMES:
        predictions[name] = {}
        for q in ids:
            c = contexts[q][name]
            generation = items[q+":"+c["prompt_sha"]]
            predictions[name][q] = {**generation, "prompt_sha":c["prompt_sha"],
                "selected_paragraph_ids":[p["paragraph_id"] for p in c["paragraphs"]],
                "complete_paragraphs":c["complete_paragraphs"]}
        report[name], scores[name] = score(predictions[name], [refs[q] for q in ids])
        for r in scores[name]:
            q = r["question_id"]
            c = contexts[q][name]
            r.update(evidence_metrics(c["paragraphs"], evidence[q]["evidence"]))
            r.update(prompt_tokens=c["prompt_tokens"], token_cap=c["token_cap"],
                     passages=len(c["paragraphs"]), complete_paragraphs=c["complete_paragraphs"],
                     outside_ranked_pool=c["outside_ranked_pool"])
        report[name].update(profile[name])
        report[name]["mean_generation_seconds"] = mean(r["seconds"] for r in predictions[name].values())
        report[name]["mean_generated_tokens"] = mean(r["generated_tokens"] for r in predictions[name].values())
    historical_report = {}
    historical_scores = {}
    for name in ("frozen","tuned","naive_fallback","abstention_review","evidence_gated_fallback"):
        historical_report[name], historical_scores[name] = score(
            {q:historical[name][q] for q in ids},[refs[q] for q in ids])
    against_original = {n:paired(scores["original"],scores[n]) for n in ARM_NAMES if n != "original"}
    against_budget = {n:paired(scores["ranked_budget"],scores[n]) for n in CONTROLLED_ARMS if n!="ranked_budget"}
    against_budget["adaptive_hierarchical"] = paired(scores["hierarchical_budget"],scores["adaptive_hierarchical"])
    hist_delta = paired(historical_scores["tuned"],scores["original"])
    hist_exact = sum(norm(predictions["original"][q]["answer"]) == norm(historical["tuned"][q]["answer"]) for q in ids)
    reproduced = abs(hist_delta["delta_pp"]) <= 1.0
    gold_ids = [q for q in ids if q in historical["gold_tuned"]]
    matched_oracle = {}
    if gold_ids:
        gold_report, gold_scores = score({q:historical["gold_tuned"][q] for q in gold_ids},[refs[q] for q in gold_ids])
        matched_oracle["historical_gold_tuned"] = gold_report
        for name in ARM_NAMES:
            r, sc = score({q:predictions[name][q] for q in gold_ids},[refs[q] for q in gold_ids])
            matched_oracle[name] = {**r, "gold_minus_reader":paired(sc,gold_scores)}
    summary = {"scope":meta["scope"], "questions":len(ids), "papers":len({refs[q]["paper_id"] for q in ids}),
               "metrics":report, "paired_vs_fresh_original":against_original,
               "controlled_budget_paired":against_budget,
               "adaptive_comparison_reference":"hierarchical_budget",
               "historical":historical_report, "fresh_original_minus_historical_tuned":hist_delta,
               "fresh_original_normalized_matches":hist_exact, "baseline_within_one_pp":reproduced,
               "matched_historical_gold_diagnostic":matched_oracle,
               "unique_generations":len(items), "policy_question_pairs":len(ids)*len(ARM_NAMES),
               "total_generation_gpu_seconds":sum(r["seconds"] for r in items.values()),
               "note": "Development-only exploratory comparisons; no held-out evaluation. "
                       "All controlled arms have a 2048-token total-prompt ceiling, not identical achieved lengths. "
                       "Unique5/10 may skip oversized passages; no paragraph truncation in new arms. "
                       "Original partial text not counted as full reference paragraphs. "
                       "Historical gold controls are not a deployable comparator. "
                       "Bootstrap intervals are paper-clustered and unadjusted for multiple comparisons. "
                       "Generation time excludes retrieval/model setup; cache reuse does not imply zero deployment latency."}
    record(out/"summary.json", summary)
    record(out/"predictions.json", predictions)
    record(out/"scores.json", scores)
    fields = ["configuration","questions","answer_f1","exact_match","answerability_accuracy","false_abstentions",
              "missed_abstentions","evidence_f1","text_gold_f1","text_recall","text_hit","mean_passages",
              "mean_prompt_tokens","mean_token_cap","mean_generation_seconds","delta_vs_original_pp","ci_low_pp","ci_high_pp"]
    with (out/"comparison.csv").open("w", newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, r in report.items():
            p = against_original.get(name,{})
            writer.writerow({"configuration":name, **{k:r[k] for k in fields[1:-3]},
                             "delta_vs_original_pp":p.get("delta_pp",0),
                             "ci_low_pp":p.get("low_pp"),"ci_high_pp":p.get("high_pp")})
    name = "scientific_evidence_v3_smoke_results.zip" if args.smoke else "scientific_evidence_v3_results.zip"
    target = out/name
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n in ("summary.json","comparison.csv","predictions.json","scores.json","context_profile.json",
                  "contexts_meta.json","plan.json","contexts.json"):
            z.write(out/n,n)
    os.replace(tmp,target)
    print("Result archive:",target,flush=True)
    if not reproduced:
        print("CAUTION: fresh baseline drift exceeds 1 pp. Compare fresh arms only; investigate before promoting.",flush=True)
    return summary


def write_resume(out):
    """Atomic portable resume snapshot. Workers persist their JSON per answer."""
    out = Path(out)
    dest = out/"scientific_evidence_v3_resume.zip"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for n in ("contexts.json", "contexts_meta.json", "context_profile.json", "plan.json"):
            if (out/n).is_file(): z.write(out/n,n)
        for p in sorted(out.glob("worker_*.json")):
            if re.fullmatch(r"worker_\d+\.json",p.name): z.write(p,p.name)
    os.replace(tmp,dest)
    return dest


def run(args):
    out = Path(args.out)
    contexts, meta = load_prepared(args)
    runtime = runtime_info()
    world = min(args.gpus, len(runtime["gpus"]), 2)
    if world < 1:
        raise ValueError("GPU count must be positive")
    plan = {"contexts": meta, "runtime": runtime, "world":world, "model":MODEL, "revision":REV,
            "quantization":"NF4 double quant float16","reader_epoch":1}
    p = out/"plan.json"
    if p.exists() and load(p)!=plan:
        raise ValueError("Run identity changed; use fresh output or restore matching runtime/GPU count.")
    record(p,plan)
    folder = prepare_snapshot(args.local_model,weights=True)
    config_check(folder,weights=True)
    tokenizer_from(folder)
    procs = []
    last_checkpoint = time.monotonic()
    write_resume(out)
    try:
        for rank in range(world):
            log = (out/f"worker_{rank}.log").open("a",encoding="utf-8")
            cmd = [sys.executable,"-u",__file__,"--action","worker","--data",args.data,"--out",args.out,
                   "--rank",str(rank),"--local-model",str(folder)]
            if args.smoke: cmd.append("--smoke")
            proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"1"})
            procs.append((proc,log))
        total = len(expected_keys(contexts,meta["ids"]))
        while True:
            statuses = [p.poll() for p,_ in procs]
            if any(s not in (None,0) for s in statuses):
                raise RuntimeError("Worker failed (see logs below). Saved generations can be resumed.")
            if all(s==0 for s in statuses):
                break
            done = sum(len(load(f)["items"]) for f in out.glob("worker_*.json"))
            print("Progress",done,"/",total,"unique generations",flush=True)
            if time.monotonic()-last_checkpoint >= 90:
                print("Resume archive refreshed:",write_resume(out),flush=True)
                last_checkpoint = time.monotonic()
            time.sleep(20)
    finally:
        for proc,log in procs:
            if proc.poll() is None: proc.terminate()
            proc.wait()
            log.close()
        print("Resume archive:",write_resume(out),flush=True)
        for rank in range(len(procs)):
            print("GPU",rank,"log tail:", "\n".join((out/f"worker_{rank}.log").read_text(errors="replace").splitlines()[-12:]),flush=True)
    return aggregate(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action",choices=["preflight","prepare","run","worker","report"],required=True)
    parser.add_argument("--root",default="/kaggle/input")
    parser.add_argument("--bundle")
    parser.add_argument("--data",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--local-model")
    parser.add_argument("--gpus",type=int,default=2)
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    {"preflight":preflight,"prepare":prepare,"run":run,"worker":worker,"report":aggregate}[args.action](args)


if __name__ == "__main__":
    main()
