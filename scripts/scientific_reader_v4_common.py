"""Shared data validation, V3 selection helpers and resumable V4 archive I/O."""
from __future__ import annotations
import hashlib,json,math,re,os,shutil,zipfile
from collections import defaultdict,Counter
from pathlib import Path
from itertools import islice

MODEL="Qwen/Qwen3-4B"
REV="1cfa9a7208912126459214e8b04321603b3df60c"
QASPER="91bc63e221475d59a6e17e4299fbfc5a919d7c7a"
EMBED="BAAI/bge-small-en-v1.5"
EMBED_REV="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
RERANK="Qwen/Qwen3-Reranker-4B"
RERANK_REV="22e683669bc0f0bd69640a1354a6d0aebcfeede5"
INPUT_MANIFEST="reader_v4_manifest.json"
INPUT_SHA="91f1147d131ef424e78142c5798b1b681968ab51f84699b233401cf1d9f4624d"
DATA_MANIFEST="reader_v4_dataset_manifest.json"
TOKENIZER_SHA="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
POLICIES=("ranked_budget","mmr_budget","adjacent_budget")
ARMS=("control","retrieval","balanced")
FIXED_BUDGET=2048
EOS=151645
PAD=151643
SEP="\n\nEvidence:\n"
STOP=set("the a an of to in for on and or is are was were by as with this that these those it from be at which what how do does did".split())
INPUT_FILES={"papers.jsonl","labels.jsonl","dev_mmr.jsonl","dev_mmr_baseline.json","v3_summary.json","references.jsonl","original_manifest.json","adapter_model.safetensors","adapter_config.json","reader_tokenizer.json"}
DATA_FILES={"train_control.jsonl","train_retrieval.jsonl","train_balanced.jsonl","validation.jsonl","dataset_audit.json","context_audit.jsonl","retrieval_plan.json","dev_mmr.jsonl","dev_mmr_baseline.json","v3_summary.json","references.jsonl","original_manifest.json","adapter_model.safetensors","adapter_config.json","reader_tokenizer.json","reader_v4_manifest.json"}

def fail(test,message):
    if not test:raise ValueError(message)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def record(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8");os.replace(tmp,p)
def rows(path):
    with Path(path).open(encoding="utf-8") as f:return [json.loads(l) for l in f if l.strip()]
def index(rs,key="question_id"):
    d={x[key]:x for x in rs};fail(len(d)==len(rs),f"Duplicate {key}");return d
def write_rows(path,rs):
    path=Path(path);tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("w",encoding="utf-8") as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(tmp,path)
def verify_folder(folder,manifest,required,expected_sha=None):
    folder=Path(folder);p=folder/manifest
    if expected_sha:fail(sha(p)==expected_sha,"Wrong manifest bytes")
    m=load(p);fail(set(m["files"])==required,"Wrong manifest member set")
    for n,v in m["files"].items():
        p=folder/n; fail(p.is_file() and p.stat().st_size==v["size"] and sha(p)==v["sha256"],"Missing/corrupt member "+n)
    return m
def stage(root,override,target,manifest,required,expected_sha=None):
    target=Path(target); roots=[Path(override)] if override else [target,Path(root),Path("/kaggle/working")]
    choices=[]
    for r in roots:
        if r.is_file():choices.append(r)
        elif r.is_dir():
            if (r/manifest).is_file(): choices.append(r)
            choices.extend(p.parent for p in r.rglob(manifest))
            choices.extend(r.rglob("*.zip"))
    problems=[]
    for p in dict.fromkeys(choices):
        try:
            if p.is_dir():
                m=verify_folder(p,manifest,required,expected_sha)
                if p.resolve()!=target.resolve():
                    target.mkdir(parents=True,exist_ok=True)
                    for n in [manifest,*required]:shutil.copyfile(p/n,target/n)
            else:
                with zipfile.ZipFile(p) as z:
                    names=z.namelist();matches=[n for n in names if n.rsplit("/",1)[-1]==manifest]
                    if not matches:continue
                    fail(len(matches)==1,"Duplicate manifest");prefix=matches[0][:-len(manifest)]
                    fail(z.getinfo(matches[0]).file_size<1_000_000,"Oversized manifest")
                    raw=z.read(matches[0]);m=json.loads(raw)
                    if expected_sha:fail(digest(raw)==expected_sha,"Wrong manifest bytes")
                    fail(set(m["files"])==required,"Wrong manifest members")
                    target.mkdir(parents=True,exist_ok=True)
                    for n,meta in m["files"].items():
                        member=prefix+n
                        fail(names.count(member)==1 and z.getinfo(member).file_size==meta["size"],"Missing/wrong ZIP member "+n)
                        with z.open(member) as f,(target/n).open("wb") as d:shutil.copyfileobj(f,d)
                        fail(sha(target/n)==meta["sha256"],"Corrupt ZIP member "+n)
                    (target/manifest).write_bytes(raw)
            m=verify_folder(target,manifest,required,expected_sha)
            print("Verified input:",p,flush=True);return target,m
        except (OSError,ValueError,KeyError,zipfile.BadZipFile) as e:problems.append(f"{p}: {e}")
    root=Path(root);print("Visible input files:",[str(x) for x in islice((p for p in root.rglob("*") if p.is_file()),35)] if root.is_dir() else [])
    raise FileNotFoundError(f"Attach correct private bundle containing {manifest}. No weight download attempted. "+"; ".join(problems[:6]))
def tokenizer(folder):
    from tokenizers import Tokenizer
    p=Path(folder)/"reader_tokenizer.json";fail(sha(p)==TOKENIZER_SHA,"Unexpected reader tokenizer")
    t=Tokenizer.from_file(str(p));fail(t.token_to_id("<|im_end|>")==EOS and t.token_to_id("<|endoftext|>")==PAD,"Wrong token IDs");return t
def atomic_zip(path,folder,names):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n in names:z.write(Path(folder)/n,n)
    os.replace(tmp,p)
def read_cache(path,repair=False):
    path=Path(path);out={}
    if not path.is_file():return out
    with path.open("rb+" if repair else "rb") as f:
        while True:
            pos=f.tell();line=f.readline()
            if not line:break
            if not line.endswith(b"\n"):
                if repair:f.truncate(pos);break
                raise ValueError("Torn final cache line")
            r=json.loads(line);q=r["question_id"];fail(q not in out,"Duplicate cache ID");out[q]=r
    return out
def append_cache(path,row):
    with Path(path).open("a",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
def assigned_policy(q,split):
    return "mmr_budget" if split=="validation" else POLICIES[int(digest(("v4:"+q).encode())[:8],16)%len(POLICIES)]
def group_sets(m):
    s=m["reader_splits"]; e=m["excluded_papers"]
    groups={k:set(s[k]) for k in ("train","validation")}
    allgroups=[*groups.values(),set(e["pilot"]),set(e["internal_evaluation"])]
    fail(list(map(len,allgroups))==[675,75,50,88] and len(set.union(*allgroups))==888,"Paper split leakage")
    return groups,allgroups[3]


def white(s):
    return " ".join(s.split())


def question_prefix(messages):
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected original two-message prompt")
    q, sep, _ = messages[1]["content"].partition(SEP)
    if not q.startswith("Question: ") or not sep:
        raise ValueError("Unexpected benchmark question format")
    return q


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


def choose_context(paper,question,scores,dense,system,count):
    # Only the paper, question and scoring outputs enter policy construction.
    row={"chunks":paper["chunks"],"orders":{"dense":dense}}
    by_id,ranked=paragraphs(row,scores)
    name=assigned_policy(question["question_id"],question["split"])
    order=policy_orders(by_id,ranked)[name]
    msg=[{"role":"system","content":system},{"role":"user","content":"Question: "+question["question"].strip()+SEP}]
    ctx=fit(order,by_id,msg,count,FIXED_BUDGET)
    return name,ctx

def build_training_row(label,ctx,policy):
    """Gold support checked AFTER label-free selection. Never synthesise none labels."""
    ids=[p["paragraph_id"] for p in ctx["paragraphs"]]
    fail(len(ids)==len(set(ids)),"Duplicate retrieved paragraphs")
    if not ids:return None,"empty"
    if label["answer_type"]!="none" and not set(label["gold_ids"])<=set(ids):
        return None,"incomplete_support"
    if label["answer_type"]=="none":fail(label["answer"]=="Unanswerable" and not label["gold_ids"],"Bad genuine none label")
    return {"example_id":label["paper_id"]+":"+label["question_id"]+":v4_"+policy,
            "paper_id":label["paper_id"],"question_id":label["question_id"],"question":label["question"],
            "answer":label["answer"],"answer_type":label["answer_type"],"variant":"retrieved_"+policy,
            "chunks":[{"paragraph_id":p["paragraph_id"],"text":p["text"]} for p in ctx["paragraphs"]],
            "messages":[*ctx["messages"],{"role":"assistant","content":label["answer"]}]}, "accepted"

def balance_train(examples):
    """Fixed-size deterministic resampling; prefer distinct examples before repeats."""
    weights={"extractive":.45,"abstractive":.25,"boolean":.15,"none":.15}
    n=len(examples);targets={k:int(w*n) for k,w in weights.items()}
    for k in sorted(weights,key=lambda k:-(n*weights[k]-targets[k]))[:n-sum(targets.values())]:targets[k]+=1
    out=[]
    for k,target in targets.items():
        group=sorted((r for r in examples if r["answer_type"]==k),key=lambda r:digest(("balance:"+r["example_id"]).encode()))
        fail(bool(group) or target==0,"Cannot balance missing answer type "+k)
        for i in range(target):
            r=group[i%len(group)];out.append({**r,"example_id":r["example_id"]+f":balanced:{i}"})
    return sorted(out,key=lambda r:digest(r["example_id"].encode()))
