"""Calibrated abstention recovery with cached MMR retrieval and a frozen Qwen reader."""
from __future__ import annotations
import argparse, importlib.metadata, json, math, os, subprocess, sys, time, zipfile
from pathlib import Path
from scientific_reader_v41_common import *

INPUT_SHA="7157c468743bffb9d831b2c39282db69f48dd3daae019a9846942f58b55fd3c5"
PHASES=("calibration","development")
POLICY_MIN_GAIN=0.25
RESUME_NAME="scientific_reader_v41_resume.zip"
EXPECTED_COUNTS={"calibration":183,"development":253}
EXPECTED_PAPERS={"calibration":72,"development":88}

def input_rows(data,phase):
    name="calibration" if phase=="smoke" else phase
    rs=rows(data/(name+"_inputs.jsonl"))
    if phase=="smoke":
        # No reference labels enter smoke selection.
        rs=sorted(rs,key=lambda r:digest(("v41-smoke:"+r["question_id"]).encode()))[:12]
    return sorted(rs,key=lambda r:r["question_id"])

def verify_input(data):
    m=verify_folder(data,MANIFEST,FILES,INPUT_SHA)
    fail(m["kind"]=="paperlens_reader_v41_inputs" and m["revision"]==QASPER and m["model_revision"]==REV,"Wrong experiment bundle")
    for n,h in (("adapter_model.safetensors",ADAPTER_SHA),("adapter_config.json",ADAPTER_CONFIG_SHA),("reader_tokenizer.json",TOKENIZER_SHA)):
        fail(sha(data/n)==h,"Wrong original reader file "+n)
    groups,dev_group=group_sets(load(data/"original_manifest.json"))
    partitions={}
    for phase,allowed in (("calibration",groups["validation"]),("development",dev_group)):
        rs=input_rows(data,phase);ref=index(rows(data/(phase+"_refs.jsonl")))
        fail(len(rs)==EXPECTED_COUNTS[phase] and set(index(rs))==set(ref),"Incorrect question inventory")
        papers={r["paper_id"] for r in rs};partitions[phase]=(set(ref),papers)
        fail(papers<=allowed and len(papers)==EXPECTED_PAPERS[phase],"Wrong paper partition")
        for r in rs:
            q=r["question_id"];rr=ref[q];p=index(r["mmr_paragraphs"],"paragraph_id")
            ids=r["base_ids"]
            fail(r["paper_id"]==rr["paper_id"] and rr["references"],"Wrong reference")
            fail(set(r)=={"question_id","paper_id","question","base_messages","base_ids","base_prompt_sha","base_tokens","mmr_paragraphs"},"Unexpected input fields")
            fail(0<len(ids)<=10 and len(ids)==len(set(ids)) and set(ids)<=set(p) and all(set(x)=={"paragraph_id","text"} for x in p.values()),"Invalid candidates")
            fail(question_prefix(r["base_messages"])=="Question: "+r["question"] and render(r["base_messages"],[p[i] for i in ids])==r["base_messages"],"Changed MMR prompt")
            fail(0<r["base_tokens"]<=BASE_CAP and digest(prompt_text(r["base_messages"]).encode())==r["base_prompt_sha"],"Changed base context")
    fail(not partitions["calibration"][0]&partitions["development"][0] and not partitions["calibration"][1]&partitions["development"][1],"Split contamination")
    cal=rows(data/"calibration_refs.jsonl")
    fail(Counter(x["references"][0]["type"] for x in cal)=={"extractive":110,"abstractive":32,"boolean":28,"none":13},"Wrong calibration answer types")
    fail(all(len(x["references"])==1 for x in cal),"Changed calibration references")
    dev=index(input_rows(data,"development"));old=load(data/"dev_mmr_baseline.json")
    fail(set(dev)==set(old) and all(dev[q]["base_prompt_sha"]==old[q]["prompt_sha"] for q in dev),"Baseline changed")
    print("Verified 183 calibration questions / 72 papers and 253 development questions / 88 papers.",flush=True)
    print("Original adapter, all reference IDs, paper partitions and exact baseline prompts verified.",flush=True)
    return m

def count_tokens(tk,msg):
    return len(tk.encode(prompt_text(msg),add_special_tokens=False).ids)

def token_preflight(data):
    tk=tokenizer(data)
    for phase in PHASES:
        fail(all(count_tokens(tk,r["base_messages"])==r["base_tokens"] for r in input_rows(data,phase)),"Baseline tokenizer parity failure")
    for word in ("Yes","No"):
        fail(len(tk.encode(word,add_special_tokens=False).ids)==1,"Verifier requires one-token Yes and No")
    return tk

def review_messages(msg):
    return [{"role":"system","content":REVIEW_SYSTEM},msg[1]]

def expanded_context(row,count):
    """Keep the exact base passages; add MMR candidates greedily, without truncation."""
    by_id=index(row["mmr_paragraphs"],"paragraph_id")
    chosen=[by_id[i] for i in row["base_ids"]]
    seen={white(x["text"]) for x in chosen}
    initial=render(row["base_messages"],chosen)
    fail(initial==row["base_messages"] and count(initial)==row["base_tokens"],"Changed initial prompt")
    for item in row["mmr_paragraphs"]:
        if item["paragraph_id"] in row["base_ids"] or not white(item["text"]) or white(item["text"]) in seen:continue
        if len(chosen)>=EXPAND_PASSAGES:break
        trial=render(initial,chosen+[item])
        if max(count(trial),count(review_messages(trial)))<=EXPAND_CAP:
            chosen.append(item);seen.add(white(item["text"]))
    msg=render(initial,chosen)
    n=count(msg);rn=count(review_messages(msg))
    fail(n<=EXPAND_CAP and rn<=EXPAND_CAP,"Expanded prompt overflow")
    ids=[x["paragraph_id"] for x in chosen]
    fail(ids[:len(row["base_ids"])]==row["base_ids"] and len(ids)==len(set(ids)),"Changed original paragraphs")
    return {"messages":msg,"paragraphs":chosen,"ids":ids,"prompt_tokens":n,"review_tokens":rn,
            "prompt_sha":digest(prompt_text(msg).encode())}

def abstains(pred):
    return norm(pred["answer"])=="unanswerable"

def valid_candidate(pred):
    return pred is not None and bool(norm(pred["answer"])) and not abstains(pred) and not pred["hit_token_limit"]

def verifier_prompt(row,expanded,answer):
    passages="\n\n".join(f"[{i}] {p['text']}" for i,p in enumerate(expanded["paragraphs"],1))
    return [{"role":"system","content":VERIFIER_SYSTEM},
            {"role":"user","content":"Question: "+row["question"]+"\n\nProposed answer: "+answer+"\n\nEvidence:\n"+passages+"\n\nIs the proposed answer fully supported and responsive? Answer Yes or No."}]

def generate(model,tk,msg,device):
    import torch
    p=tk.encode(prompt_text(msg),add_special_tokens=False).ids
    ids=torch.tensor([p],device=device,dtype=torch.long)
    torch.cuda.synchronize(device);start=time.monotonic()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=MAX_NEW,
                           eos_token_id=[EOS,PAD],pad_token_id=PAD,use_cache=True)
    torch.cuda.synchronize(device)
    toks=out[0,len(p):].tolist();stop=next((i for i,t in enumerate(toks) if t in (EOS,PAD)),len(toks))
    return dict(answer=clean(tk.decode(toks[:stop],skip_special_tokens=True)),hit_token_limit=stop==MAX_NEW,
                prompt_tokens=len(p),generated_tokens=stop,seconds=time.monotonic()-start,
                prompt_sha=digest(prompt_text(msg).encode()))

def verify_candidate(model,tk,row,expanded,answer,device):
    """The unadapted base reader judges a candidate against the same evidence."""
    import torch
    msg=verifier_prompt(row,expanded,answer)
    p=tk.encode(prompt_text(msg),add_special_tokens=False).ids
    if len(p)>VERIFIER_CAP:return {"margin":None,"reason":"verifier_budget","prompt_tokens":len(p),"seconds":0.0}
    ids=torch.tensor([p],device=device,dtype=torch.long)
    yes,no=[tk.encode(x,add_special_tokens=False).ids[0] for x in ("Yes","No")]
    torch.cuda.synchronize(device);start=time.monotonic()
    with model.disable_adapter(),torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        margin=float((logits[yes]-logits[no]).item())
    torch.cuda.synchronize(device)
    fail(math.isfinite(margin),"Nonfinite verification score")
    return dict(margin=margin,reason="scored",prompt_tokens=len(p),seconds=time.monotonic()-start)

def infer_one(row,model,tk,device,smoke=False):
    base=generate(model,tk,row["base_messages"],device)
    fail(base["prompt_sha"]==row["base_prompt_sha"] and base["prompt_tokens"]==row["base_tokens"],"Baseline changed during inference")
    result=dict(question_id=row["question_id"],paper_id=row["paper_id"],base=base,expanded=None,review=None,
                expanded_ids=None,expanded_prompt_tokens=None,verification={},smoke_probe=None)
    if not (abstains(base) or smoke):return result
    exp=expanded_context(row,lambda msg:count_tokens(tk,msg))
    result.update(expanded_ids=exp["ids"],expanded_prompt_tokens=exp["prompt_tokens"])
    if exp["prompt_sha"]!=base["prompt_sha"]:
        result["expanded"]=generate(model,tk,exp["messages"],device)
    # Always generate both rescue candidates offline. The selected policy can
    # short-circuit at the first passing one in a deployed implementation.
    # A second opinion from the original base model, with the LoRA disabled.
    # It may answer more often than the scientific adapter; every deployable
    # rescue still has to pass the validation-calibrated verifier.
    with model.disable_adapter():
        result["review"]=generate(model,tk,review_messages(exp["messages"]),device)
    for name in ("expanded","review"):
        pred=result[name]
        if valid_candidate(pred):
            result["verification"][name]=verify_candidate(model,tk,row,exp,pred["answer"],device)
    if smoke and not result["verification"]:
        # Exercise the actual verifier forward pass even if the smoke model abstains.
        result["smoke_probe"]=verify_candidate(model,tk,row,exp,"Yes",device)
    return result

def select_answer(row,policy):
    base=row["base"]
    # Preserve every non-abstaining baseline answer; recovery is targeted.
    if not abstains(base) or policy["kind"]=="baseline":return base,"base"
    kind=policy["kind"]
    names=("expanded",) if kind=="expansion_only" else ("expanded","review")
    fail(kind in ("expansion_only","ungated_review","verified"),"Unknown policy kind")
    for n in names:
        cand=row.get(n)
        if not valid_candidate(cand):continue
        if kind=="verified":
            v=row["verification"].get(n,{})
            margin=v.get("margin")
            if margin is None or not math.isfinite(margin) or margin<policy["threshold"]:continue
        return cand,n
    return base,"base"

def apply_policy(cache,policy):
    out={};decisions={}
    for q,r in cache.items():
        pred,source=select_answer(r,policy)
        out[q]={"answer":pred["answer"],"hit_token_limit":pred["hit_token_limit"]}
        decisions[q]=source
    return out,decisions

def metric_for(cache,refs,policy):
    pred,dec=apply_policy(cache,policy)
    stats,details=score(pred,refs)
    return stats,details,dec

def calibrate(cache,refs):
    """Select using calibration labels only. No development data argument."""
    fail(len(cache)==len(refs) and set(cache)==set(index(refs)) and len(refs)>0,"Calibration inventory mismatch")
    base={"kind":"baseline"};bs,bd,_=metric_for(cache,refs,base)
    table=[];choices=[]
    for threshold in THRESHOLDS:
        policy={"kind":"verified","threshold":threshold}
        stat,_,dec=metric_for(cache,refs,policy)
        gain=stat["answer_f1"]-bs["answer_f1"]
        eligible=(stat["missed_abstentions"]<=bs["missed_abstentions"] and
                  stat["false_abstentions"]<bs["false_abstentions"] and gain>=POLICY_MIN_GAIN)
        entry=dict(policy=policy,answer_f1=stat["answer_f1"],delta_pp=gain,
                   false_abstentions=stat["false_abstentions"],missed_abstentions=stat["missed_abstentions"],
                   answerability_accuracy=stat["answerability_accuracy"],rescued=sum(v!="base" for v in dec.values()),eligible=eligible)
        table.append(entry)
        if eligible:choices.append(entry)
    # Highest validation F1; ties favor stricter verification.
    chosen=max(choices,key=lambda x:(x["answer_f1"],x["policy"]["threshold"]))["policy"] if choices else base
    cs,cd,dec=metric_for(cache,refs,chosen)
    diagnostics={}
    for kind in ("expansion_only","ungated_review"):
        diagnostics[kind]=metric_for(cache,refs,{"kind":kind})[0]
    return chosen,dict(baseline=bs,selected=cs,selected_policy=chosen,threshold_grid=table,
                       diagnostics=diagnostics,decisions=dict(Counter(dec.values())),
                       selection_rule={"min_answer_f1_gain_pp":POLICY_MIN_GAIN,"max_extra_missed_abstentions":0,
                                       "requires_fewer_false_abstentions":True,"tie_break":"higher threshold",
                                       "fallback":"baseline"})
def validate_cache(cache,rs,smoke=False):
    exp=index(rs);fail(set(cache)<=set(exp),"Unexpected cached question IDs")
    for q,r in cache.items():
        s=exp[q];b=r["base"]
        fail(r["paper_id"]==s["paper_id"] and b["prompt_sha"]==s["base_prompt_sha"] and b["prompt_tokens"]==s["base_tokens"],"Cached baseline mismatch")
        if r["expanded_ids"] is not None:
            ids=r["expanded_ids"]
            fail(ids[:len(s["base_ids"])]==s["base_ids"] and len(ids)==len(set(ids))<=EXPAND_PASSAGES and set(ids)<={x["paragraph_id"] for x in s["mmr_paragraphs"]},"Invalid cached expansion")
            fail(r["review"] is not None and r["expanded_prompt_tokens"]<=EXPAND_CAP,"Incomplete rescue record")
            fail(set(r["verification"])=={n for n in ("expanded","review") if valid_candidate(r[n])},"Missing candidate verification")
            for n,v in r["verification"].items():
                fail(n in ("expanded","review") and valid_candidate(r[n]) and (v["margin"] is None or math.isfinite(v["margin"])),"Invalid verifier cache")
        else:
            fail(not smoke and not abstains(b) and r["expanded"] is None and r["review"] is None and not r["verification"],"Missing rescue for abstention")

def expected_plan(data,phase,world,policy_sha):
    import torch
    runtime={n:importlib.metadata.version(n) for n in ("torch","transformers","accelerate","bitsandbytes","peft","tokenizers")}
    code={n:sha(Path(__file__).with_name(n)) for n in ("scientific_reader_v41.py","scientific_reader_v41_common.py")}
    return dict(version="4.1",phase=phase,input_sha=INPUT_SHA,implementation=code,model=MODEL,revision=REV,
                adapter_sha=ADAPTER_SHA,runtime=runtime,precision="FP16 NF4 double quant SDPA",world=world,
                reader_roles={"baseline":"original adapter","expanded":"original adapter","review":"adapter disabled","verifier":"adapter disabled"},
                gpus=[torch.cuda.get_device_name(i) for i in range(world)],
                question_ids=[r["question_id"] for r in input_rows(data,phase)],policy_sha=policy_sha,
                generation=dict(max_new=MAX_NEW,deterministic=True,base_cap=BASE_CAP,expand_cap=EXPAND_CAP,
                                expand_passages=EXPAND_PASSAGES,verifier_cap=VERIFIER_CAP))

def phase_cache(folder,plan,repair=False):
    result={}
    for rank in range(plan["world"]):
        part=read_cache(folder/f"rank{rank}.jsonl",repair=repair)
        fail(set(part)<=set(plan["question_ids"][rank::plan["world"]]) and not set(part)&set(result),"Invalid rank shard")
        result.update(part)
    return result

def snapshot(out):
    """Atomic, portable CPU-only resume ZIP of all complete JSONL records."""
    out.mkdir(parents=True,exist_ok=True);tmp=out/(RESUME_NAME+".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for phase in PHASES:
            folder=out/phase
            if (folder/"plan.json").is_file():
                z.write(folder/"plan.json",f"{phase}/plan.json")
                for p in folder.glob("rank*.jsonl"):
                    raw=p.read_bytes();end=raw.rfind(b"\n")+1
                    z.writestr(f"{phase}/{p.name}",raw[:end])
        # Policy is rederived and compared on every resume.
        if (out/"policy.json").is_file():z.write(out/"policy.json","policy.json")
    os.replace(tmp,out/RESUME_NAME)

def restore(out,source):
    fail(not any((out/p/"plan.json").exists() for p in PHASES) and not (out/"policy.json").exists(),"Restore into a fresh work directory (or omit RESUME_ZIP for an existing run)")
    with zipfile.ZipFile(source) as z:
        names=z.namelist();allowed={"policy.json"}|{f"{p}/{n}" for p in PHASES for n in ("plan.json","rank0.jsonl","rank1.jsonl")}
        fail(len(names)==len(set(names)) and set(names)<=allowed and z.testzip() is None,"Invalid resume archive")
        fail("calibration/plan.json" in names,"Resume archive has no calibration plan")
        for n in names:
            target=out/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
    print("Restored complete cached records from",source,flush=True)

def worker(a):
    import torch
    from safetensors.torch import load_file
    phase=a.phase;folder=a.out/phase;plan=load(folder/"plan.json")
    fail(a.rank<plan["world"] and plan["phase"]==phase and plan["input_sha"]==INPUT_SHA,"Wrong worker run")
    torch.cuda.set_device(a.rank);device=torch.device("cuda",a.rank);torch.manual_seed(SEED)
    records=input_rows(a.data,phase)[a.rank::plan["world"]]
    path=folder/f"rank{a.rank}.jsonl";done=read_cache(path,repair=True)
    validate_cache(done,records,phase=="smoke")
    if len(done)==len(records):return
    tk=tokenizer(a.data);model=load_reader(Path(a.model_path),a.rank,torch.float16)
    load_adapter(model,load_file(str(a.data/"adapter_model.safetensors"),device="cpu"))
    model.eval();model.gradient_checkpointing_disable();model.config.use_cache=True
    for row in records:
        q=row["question_id"]
        if q in done:continue
        result=infer_one(row,model,tk,device,smoke=phase=="smoke")
        append_cache(path,result);done[q]=result
        print(f"{phase} | GPU {a.rank}: {len(done)}/{len(records)}",flush=True)

def run_phase(a,phase,deadline,policy_sha=None):
    import torch
    folder=a.out/phase;folder.mkdir(parents=True,exist_ok=True)
    plan=expected_plan(a.data,phase,a.world,policy_sha);p=folder/"plan.json"
    if p.exists():fail(load(p)==plan,"Run plan mismatch. Use original GPU count/runtime/code or a fresh output folder.")
    else:record(p,plan)
    rs=input_rows(a.data,phase);cache=phase_cache(folder,plan,repair=True);validate_cache(cache,rs,phase=="smoke")
    if len(cache)==len(rs):
        print(phase,"already complete",len(cache),flush=True);return cache
    if deadline and time.monotonic()>=deadline:
        print("Time limit reached. Resume ZIP retained.",flush=True);snapshot(a.out);return None
    # Single shared model snapshot; independent GPU worker replicas.
    model_path=prepare_snapshot(weights=True)
    fail(sha(model_path/"tokenizer.json")==TOKENIZER_SHA,"Wrong pinned model tokenizer")
    cfg=load(model_path/"config.json")
    fail((cfg["model_type"],cfg["hidden_size"],cfg["num_hidden_layers"])==("qwen3",2560,36),"Wrong reader model")
    if deadline and time.monotonic()>=deadline:
        print("Time cap reached during model download; cached progress retained.",flush=True);snapshot(a.out);return None
    procs=[];timed_out=False
    try:
        for rank in range(a.world):
            if set(cache)>=set(plan["question_ids"][rank::a.world]):continue
            cmd=[sys.executable,"-u",__file__,"worker","--data",str(a.data),"--out",str(a.out),"--phase",phase,"--rank",str(rank),"--model-path",str(model_path)]
            procs.append(subprocess.Popen(cmd))
        while any(p.poll() is None for p in procs):
            fail(not any(p.poll() not in (None,0) for p in procs),"Worker failed. Completed cache records retained.")
            if phase!="smoke":snapshot(a.out)
            if deadline and time.monotonic()>=deadline:
                timed_out=True;break
            time.sleep(10)
        if not timed_out:fail(all(p.returncode==0 for p in procs),"Worker failed. Completed cache records retained.")
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        if phase!="smoke":snapshot(a.out)
    cache=phase_cache(folder,plan,repair=True);validate_cache(cache,rs,phase=="smoke")
    if timed_out and len(cache)<len(rs):
        print("Paused safely at",len(cache),"/",len(rs),"questions. Download resume ZIP.",flush=True);return None
    fail(len(cache)==len(rs),"Incomplete phase")
    return cache

def completed_calibration(a):
    folder=a.out/"calibration";p=folder/"plan.json"
    fail(p.is_file(),"No calibration cache. Run calibration first or restore resume ZIP.")
    plan=load(p)
    fail(plan==expected_plan(a.data,"calibration",a.world,None),"Calibration plan mismatch")
    cache=phase_cache(folder,plan,repair=True)
    rs=input_rows(a.data,"calibration");validate_cache(cache,rs)
    fail(len(cache)==len(rs)==183,"Calibration incomplete")
    return cache

def freeze_policy(a,cache):
    refs=rows(a.data/"calibration_refs.jsonl")
    chosen,report=calibrate(cache,refs)
    # The policy fingerprint is independent of filesystem paths and tied to
    # every validation prediction, not merely summary F1.
    obj=dict(input_sha=INPUT_SHA,calibration_questions=len(cache),calibration_cache_sha=digest(json.dumps(cache,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()),
             calibration_plan_sha=sha(a.out/"calibration"/"plan.json"),policy=chosen,
             thresholds=list(THRESHOLDS),rule=report["selection_rule"])
    path=a.out/"policy.json"
    if path.is_file():fail(load(path)==obj,"Previously frozen policy differs. No development evaluation.")
    else:record(path,obj)
    report["scope"]="inner calibration split only; one chosen original reference per question"
    record(a.out/"calibration_summary.json",report)
    snapshot(a.out)
    print("Frozen policy:",json.dumps(chosen),flush=True)
    print("Calibration scores:",json.dumps({k:report[k]["answer_f1"] for k in ("baseline","selected")}),flush=True)
    atomic_zip(a.out/"scientific_reader_v41_calibration_results.zip",a.out,["policy.json","calibration_summary.json"])
    return obj

def coverage_subgroups(details,refs):
    lookup=index(refs);grouped=defaultdict(list)
    for d in details:
        r=lookup[d["question_id"]]
        k=("complete" if r["base_text_recall"]==1 else "partial" if r["base_text_recall"]>0 else "no_hit") if r["base_has_text_gold"] else "no_annotated_text"
        grouped[k].append(d)
    return {k:{"questions":len(v),"answer_f1":100*sum(x["answer_f1"] for x in v)/len(v),
               "false_abstentions":sum(x["false_abstention"] for x in v),"missed_abstentions":sum(x["missed_abstention"] for x in v)} for k,v in grouped.items()}

def paired_answerability(before,after):
    """Paper-clustered interval for the difference in answerability accuracy."""
    b=index(before);c=index(after)
    fail(set(b)==set(c),"Unpaired answerability scores")
    group=defaultdict(list)
    for q,x in b.items():
        y=c[q];fail(x["paper_id"]==y["paper_id"] and x["determinate"]==y["determinate"],"Changed scoring denominator")
        if x["determinate"]:
            ok=lambda r:int(not (r["false_abstention"] or r["missed_abstention"]))
            group[x["paper_id"]].append(100*(ok(y)-ok(x)))
    sums=np.array([sum(group[p]) for p in sorted(group)]);n=np.array([len(group[p]) for p in sorted(group)])
    fail(len(n)>0,"Empty determinate answerability sample")
    ix=np.random.default_rng(SEED).integers(len(n),size=(4000,len(n)))
    lo,hi=np.quantile(sums[ix].sum(1)/n[ix].sum(1),[.025,.975])
    return dict(delta_pp=float(sums.sum()/n.sum()),low_pp=float(lo),high_pp=float(hi),draws=4000,seed=SEED,papers=len(n))

def rescue_diagnostics(base_details,selected_details,decisions):
    b=index(base_details);s=index(selected_details)
    rescued=[q for q in decisions if decisions[q]!="base"]
    return dict(rescued_questions=len(rescued),recovered_answerable=sum(b[q]["false_abstention"] and not s[q]["false_abstention"] for q in rescued),
                new_missed_abstentions=sum(s[q]["missed_abstention"] and not b[q]["missed_abstention"] for q in rescued),
                positive_f1_rescues=sum(s[q]["answer_f1"]>0 for q in rescued),exact_match_rescues=sum(s[q]["exact_match"] for q in rescued))

def report_development(a,cache,frozen):
    refs=rows(a.data/"development_refs.jsonl");old=load(a.data/"dev_mmr_baseline.json")
    policies={"baseline":{"kind":"baseline"},"expansion_only":{"kind":"expansion_only"},
              "ungated_review":{"kind":"ungated_review"},"calibrated":frozen["policy"]}
    predictions={};details={};metrics={};decisions={};subgroups={}
    for name,policy in policies.items():
        p,d=apply_policy(cache,policy);predictions[name]=p;decisions[name]=d
        metrics[name],details[name]=score(p,refs)
        subgroups[name]=coverage_subgroups(details[name],refs)
    history,histdetails=score(old,refs);base=predictions["baseline"]
    parity={"normalized_answer_agreement":sum(norm(base[q]["answer"])==norm(old[q]["answer"]) for q in old)/len(old),
            "f1_delta_pp":metrics["baseline"]["answer_f1"]-history["answer_f1"]}
    parity["passed"]=parity["normalized_answer_agreement"]>=.95 and abs(parity["f1_delta_pp"])<=.5
    calls=Counter();seconds=0.0
    for r in cache.values():
        for n in ("base","expanded","review"):
            if r[n] is not None:calls[n]+=1;seconds+=r[n]["seconds"]
        for x in r["verification"].values():calls["verifier"]+=x["reason"]=="scored";seconds+=x["seconds"]
    summary=dict(scope="internal development only; not official held-out test",questions=len(refs),
        frozen_policy=frozen,config=load(a.out/"development"/"plan.json"),metrics=metrics,historical_v3_mmr=history,
        baseline_parity=parity,paired_vs_fresh_baseline={name:paired(details["baseline"],d) for name,d in details.items() if name!="baseline"},
        calibrated_vs_historical=paired(histdetails,details["calibrated"]),by_base_evidence_coverage=subgroups,
        paired_answerability_vs_baseline={name:paired_answerability(details["baseline"],d) for name,d in details.items() if name!="baseline"},
        rescue_diagnostics={name:rescue_diagnostics(details["baseline"],d,decisions[name]) for name,d in details.items() if name!="baseline"},
        decision_counts={n:dict(Counter(d.values())) for n,d in decisions.items()},
        offline_generation_and_verification_calls=dict(calls),summed_gpu_seconds=seconds,
        note="The original adapter generates baseline and expanded answers; the review and verifier disable it. All use the same Qwen3-4B backbone, so verification is not independent. Offline evaluation computes both rescue candidates. Only the calibration-selected policy is eligible for deployment.")
    for n,x in (("summary",summary),("predictions",predictions),("scores",details),("decisions",decisions),("candidate_cache",cache)):
        record(a.out/(n+".json"),x)
    atomic_zip(a.out/"scientific_reader_v41_results.zip",a.out,["summary.json","predictions.json","scores.json","decisions.json","candidate_cache.json","policy.json","calibration_summary.json"])
    print(json.dumps({"policy":frozen["policy"],"baseline_parity":parity,"metrics":metrics,
                      "paired_vs_fresh_baseline":summary["paired_vs_fresh_baseline"],
                      "rescue_diagnostics":summary["rescue_diagnostics"]},indent=2),flush=True)
    if not parity["passed"]:print("WARNING: baseline parity failed; do not treat development comparisons as verified.",flush=True)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["inspect","smoke","calibrate","evaluate","all","worker"])
    p.add_argument("--root",default="/kaggle/input");p.add_argument("--bundle");p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--world",type=int,default=2);p.add_argument("--resume");p.add_argument("--max-minutes",type=float,default=0)
    p.add_argument("--phase",choices=["smoke",*PHASES]);p.add_argument("--rank",type=int,default=0);p.add_argument("--model-path")
    a=p.parse_args()
    if a.mode=="worker":worker(a);return
    a.data,_=stage(a.root,a.bundle,a.data,MANIFEST,FILES,INPUT_SHA)
    verify_input(a.data)
    if a.mode=="inspect":return
    import torch
    fail(torch.cuda.is_available() and a.world in (1,2) and torch.cuda.device_count()>=a.world,"Select a real CUDA GPU session")
    fail(a.max_minutes>=0,"Negative time cap")
    token_preflight(a.data)
    a.out.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+a.max_minutes*60 if a.max_minutes else None
    if a.resume:
        fail(a.mode!="smoke","Smoke uses a separate output folder; do not restore a full cache there")
        restore(a.out,a.resume)
    if a.mode=="smoke":
        cache=run_phase(a,"smoke",deadline)
        if cache is not None:
            fail(any(v["verification"] or v["smoke_probe"] for v in cache.values()),"Verifier not exercised")
            record(a.out/"smoke_summary.json",{"questions":len(cache),"verification_exercised":True,"note":"Smoke only; no policy selected"})
            print("GPU smoke passed: generation and verification completed.",flush=True)
        return
    if a.mode in ("calibrate","all"):
        cache=run_phase(a,"calibration",deadline)
        if cache is None:return
    else:cache=completed_calibration(a)
    frozen=freeze_policy(a,cache)
    if a.mode=="calibrate":return
    cache=run_phase(a,"development",deadline,sha(a.out/"policy.json"))
    if cache is not None:report_development(a,cache,frozen)
    snapshot(a.out)

if __name__=="__main__":main()
