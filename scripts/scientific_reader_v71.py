"""V7.1: question-only selection before generation, with frozen V5 reader."""
from __future__ import annotations
import argparse, json, math, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import scientific_benchmark_v5 as v5
import scientific_evidence_v6 as v6
import scientific_reader_v7 as v7

V7_SHA="24e8c4dfaa79d3a6ce631c6fb03ff97fd11dc0efb24f34c87bb8894862c80f86"
PARENT_PLAN="2dd620d0b8b7ef84245664df83aa41e6e4712e2593946daf2bd65fefab82da2d"
PARENT_ANSWERS="e95b71697916a4c8e3a4b5c25f0b8d803f84ca644aadb5f36c60cb888d950b31"
TRAINING_SHA="d6aecef0206a2a0847d481a99fcba16fe84c33ec23888b20731324dfd1ddf6ae"
STAGES=("rank","reader")
NEW=("order_top3","focus_top3","focus_top5")
ARMS=("adaptive_base","base_mmr",*NEW,"focus3_fallback")
REQUIRED=("training.json","config.json","model.safetensors","tokenizer_config.json")
OPTIONAL=("tokenizer.json","special_tokens_map.json","vocab.txt","added_tokens.json")
check=v7.check

def canonical(obj):
    return v5.digest(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode())

def protocol():
    return dict(version="7.1-focused-reader",scope="V7 calibration only: 509 questions, 141 papers; no test or confirmation",
        arms=list(ARMS),primary="focus3_fallback vs adaptive_base",secondary=["focus_top3 vs order_top3","focus_top3 vs base_mmr","focus_top5 vs base_mmr"],
        selection="Rank only pre-generation MMR paragraphs with V6 question-only masked answer; ties by MMR order; preserve original MMR order of selected IDs",
        fallback="If focus_top3 is empty, unanswerable, or hits token limit, use unchanged original adaptive policy; reuse identical prompts",
        reader="Frozen V5 epoch-1 adapter, original prompt, greedy NF4 FP16, original token limits; no further training",
        selector="Existing V6 trained MiniLM; max length 512, FP16 autocast; no candidate answer supplied",
        note="Development ablation only. No automated winner, no official evidence attribution score; selected context coverage is not citation quality.")

def stage_selector(source,folder):
    source=Path(source); folder.mkdir(parents=True,exist_ok=True)
    z=None
    try:
        if source.is_dir():
            names=[p.name for p in source.iterdir() if p.is_file()]
            read=lambda n:(source/n).read_bytes()
        else:
            z=zipfile.ZipFile(source)
            names=z.namelist()
            check(len(names)==len(set(names)),"Duplicate selector ZIP member")
            markers=[n for n in names if n.rsplit("/",1)[-1]=="training.json"]
            check(len(markers)==1,"Selector ZIP must contain one training.json")
            prefix=markers[0][:-len("training.json")]
            names=[n[len(prefix):] for n in names if n.startswith(prefix)]
            read=lambda n:z.read(prefix+n)
        check(set(REQUIRED)<=set(names) and ("tokenizer.json" in names or "vocab.txt" in names),"Incomplete selector export; attach scientific_evidence_v6_selector.zip, not results")
        check(v5.digest(read("training.json"))==TRAINING_SHA,"Selector training metadata is not the completed V6 run")
        for n in REQUIRED+OPTIONAL:
            if n not in names:continue
            raw=read(n)
            target=folder/n
            if target.exists():check(v5.sha(target)==v5.digest(raw),"Conflicting selector file: "+n)
            else:
                tmp=target.with_suffix(".partial");tmp.write_bytes(raw);os.replace(tmp,target)
        check(v5.load(folder/"config.json").get("num_labels",len(v5.load(folder/"config.json").get("id2label",{})))==1,"Selector must emit one logit")
    finally:
        if z is not None:z.close()
    return selector_hashes(folder)

def selector_hashes(folder):
    check(set(REQUIRED)<={p.name for p in folder.iterdir()},"Missing selector files")
    check(v5.sha(folder/"training.json")==TRAINING_SHA,"Selector metadata mismatch")
    return {p.name:v5.sha(p) for p in sorted(folder.iterdir()) if p.name in REQUIRED+OPTIONAL}

def safe_restore(source,out,kind,stages,plan_sha,allowed=None):
    """Only import expected per-question files, never extract arbitrary ZIP paths."""
    z,read=v7.source_reader(source)
    try:
        m=json.loads(read("resume_manifest.json")); files=m["files"]
        check(m["kind"]==kind and files["plan.json"]==plan_sha,"Resume plan mismatch (attach original archive; match runtime)")
        if z is not None:check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())=={"resume_manifest.json",*files},"Unexpected ZIP inventory")
        qids=set(v5.load(out/"plan.json")["question_ids"])
        for n,h in files.items():
            parts=n.split("/")
            check(n=="plan.json" or (len(parts)==2 and parts[0] in stages and parts[1].endswith(".json") and parts[1][:-5] in qids),"Unexpected resume member "+n)
            if n!="plan.json" and allowed is not None and parts[0] not in allowed:continue
            raw=read(n);check(v5.digest(raw)==h,"Checksum mismatch "+n)
            target=out/n
            if target.exists():check(v5.sha(target)==h,"Conflicting local saved record "+n)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_suffix(".partial");tmp.write_bytes(raw);os.replace(tmp,target)
    finally:
        if z is not None:z.close()

def prepare(a):
    check(v5.sha(Path(v7.__file__))==V7_SHA,"Frozen V7 source changed")
    check(a.selector is not None and a.parent is not None,"Attach both V6 selector and V7 resume")
    print("Selector files verified:",selector_hashes_after_stage(a),flush=True)
    a.resume=None;a.v6_resume=None
    v7.prepare(a)
    out=a.work/"dev";ps=v5.sha(out/"plan.json")
    check(ps==PARENT_PLAN,"V7 original runtime/plan mismatch. Match V7 Python, CUDA, torch and dependency versions.")
    safe_restore(a.parent,out,"paperlens_v7_resume",v7.STAGES,ps,("retrieval","reader"))
    print("Baseline progress:",v7.progress(out),flush=True)

def selector_hashes_after_stage(a):
    return stage_selector(a.selector,a.work/"selector")

def baseline(a,qid,pid):
    out=a.work/"dev";rp=out/"retrieval"/(qid+".json");bp=out/"reader"/(qid+".json")
    r=v5.cache_record(rp,PARENT_PLAN,qid);b=v5.cache_record(bp,PARENT_PLAN,qid)
    check(r is not None and b is not None and r["paper_id"]==b["paper_id"]==pid and b["retrieval_sha"]==v5.sha(rp),"Baseline lineage mismatch "+qid)
    final=v7.reader_baseline(r,b)
    return r,b,final,v5.sha(rp),v5.sha(bp)

def parent_digest(a):
    out=a.work/"dev"
    check(v5.sha(out/"plan.json")==PARENT_PLAN,"Changed V7 plan")
    for stage in ("retrieval","reader"):v7.inventory(out,stage)
    data=[];answers=[]
    for p in v5.load(a.work/"dev_questions.json"):
        for q in p["questions"]:
            qid=q["question_id"];_,b,_,rh,bh=baseline(a,qid,p["id"])
            data.append((qid,rh,bh));answers.append((qid,b["answer"]))
    check(canonical(sorted(answers))==PARENT_ANSWERS,"Parent answers differ from completed V7 results. Recover the exact V7 resume; do not compare different baselines.")
    return canonical(sorted(data))

def focus_plan(a):
    out=a.work/"focused";out.mkdir(exist_ok=True)
    plan=dict(mode="dev",question_ids=v5.load(a.work/"dev/plan.json")["question_ids"],
        parent_plan=PARENT_PLAN,parent_records=parent_digest(a),source_sha=v5.sha(Path(__file__)),
        selector=selector_hashes(a.work/"selector"),protocol=protocol(),runtime=v5.runtime())
    return plan

def lock(a):
    p=a.work/"focused/plan.json";plan=focus_plan(a)
    if p.exists():check(v5.load(p)==plan,"V7.1 plan differs: preserve same baseline, selector, code and runtime")
    else:v5.record(p,plan)
    if a.focus_resume:safe_restore(a.focus_resume,p.parent,"paperlens_v71_resume",STAGES,v5.sha(p))
    snapshot(a.work)
    print("V7.1 plan:",v5.sha(p),"progress:",progress(a.work),flush=True)

def get_plan(a):
    p=a.work/"focused/plan.json";plan=v5.load(p)
    check(plan["source_sha"]==v5.sha(Path(__file__)) and plan["protocol"]==protocol() and plan["parent_plan"]==PARENT_PLAN,"Changed V7.1 plan")
    check(plan["selector"]==selector_hashes(a.work/"selector"),"Changed selector")
    return plan,v5.sha(p)

def progress(work):
    return {s:len(list((work/"focused"/s).glob("*.json"))) for s in STAGES}

def snapshot(work):
    out=work/"focused";plan=out/"plan.json"
    if not plan.exists():return
    target=work/"scientific_reader_v71_resume.zip";tmp=target.with_suffix(".partial")
    paths=[plan]+sorted(p for s in STAGES for p in (out/s).glob("*.json"))
    hashes={}
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:
            n=p.relative_to(out).as_posix();raw=p.read_bytes();hashes[n]=v5.digest(raw);z.writestr(n,raw)
        z.writestr("resume_manifest.json",json.dumps(dict(kind="paperlens_v71_resume",files=hashes)))
    os.replace(tmp,target)

def selection(ids,scores,k):
    check(len(ids)==len(set(ids))==len(scores) and all(math.isfinite(x) for x in scores),"Invalid rank vector")
    chosen=set(sorted(range(len(ids)),key=lambda i:(-scores[i],i))[:k])
    return [v for i,v in enumerate(ids) if i in chosen]

def selected_arms(ids,scores):
    return dict(order_top3=ids[:3],focus_top3=selection(ids,scores,3),focus_top5=selection(ids,scores,5))

def rank_query(question):
    return v6.prompt(question,"")

def fallback(pred):
    return not v5.valid_candidate(pred)

def pending(a,stage,ps):
    out=a.work/"focused"/stage
    allpapers=v5.load(a.work/"dev_questions.json")[a.rank::a.world]
    return [(p,qs) for p in allpapers if (qs:=[q for q in p["questions"] if v5.cache_record(out/(q["question_id"]+".json"),ps,q["question_id"]) is None])]

def rank_worker(a):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    _,ps=get_plan(a);todo=pending(a,"rank",ps)
    if not todo:return
    device=torch.device("cuda",a.rank);torch.cuda.set_device(a.rank);torch.manual_seed(v5.SEED)
    folder=a.work/"selector";tk=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).to(device).eval()
    count=0;total=sum(len(qs) for p,qs in todo)
    for p,qs in todo:
        by=v7.paragraph_map(p)
        for q in qs:
            qid=q["question_id"];r,_,_,rh,_=baseline(a,qid,p["id"])
            ids=r["contexts"]["mmr"]["ids"]
            start=time.monotonic();scores=[]
            if ids:
                x=tk([rank_query(q["question"])]*len(ids),[by[i]["text"] for i in ids],padding=True,truncation=True,max_length=v6.MAX_LEN,return_tensors="pt").to(device)
                with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
                    scores=model(**x).logits.float().reshape(-1).cpu().tolist()
            selected_arms(ids,scores)
            v5.record(a.work/"focused/rank"/(qid+".json"),dict(plan_sha=ps,question_id=qid,paper_id=p["id"],retrieval_sha=rh,ids=ids,scores=scores,seconds=time.monotonic()-start))
            count+=1
            if count%50==0 or count==total:print(f"Selector GPU {a.rank}: {count}/{total}",flush=True)

def inputs(a,p,q,by,tk,ps):
    qid=q["question_id"];r,b,final,rh,bh=baseline(a,qid,p["id"])
    rank_path=a.work/"focused/rank"/(qid+".json");s=v5.cache_record(rank_path,ps,qid)
    check(s is not None and s["paper_id"]==p["id"] and s["retrieval_sha"]==rh and s["ids"]==r["contexts"]["mmr"]["ids"],"Rank lineage mismatch")
    ids=selected_arms(s["ids"],s["scores"])
    base_msg=v5.get_context_messages(q,by,r["contexts"]["mmr"],tk)
    final_msg=v5.get_context_messages(q,by,r["contexts"][b["context_role"]],tk)
    messages={k:v7.original_messages(q["question"],by,v) for k,v in ids.items()}
    for m in messages.values():check(v5.count_tokens(tk,m)<=v5.BASE_CAP,"Focused prompt exceeds original base cap")
    check_pred(b["base"],base_msg,tk);check_pred(final,final_msg,tk)
    if b["expanded_attempt"] is not None:check_pred(b["expanded_attempt"],v5.get_context_messages(q,by,r["contexts"]["expanded"],tk),tk)
    return r,b,final,s,ids,messages,dict(retrieval_sha=rh,baseline_sha=bh,rank_sha=v5.sha(rank_path))

def check_pred(pred,msg,tk):
    check(pred["prompt_sha"]==v5.digest(v5.prompt_text(msg).encode()) and pred["prompt_tokens"]==v5.count_tokens(tk,msg),"Prompt checksum mismatch")

def reader_worker(a):
    import torch
    from safetensors.torch import load_file
    _,ps=get_plan(a);todo=pending(a,"reader",ps)
    if not todo:return
    torch.cuda.set_device(a.rank);torch.manual_seed(v5.SEED);device=torch.device("cuda",a.rank)
    tk=v5.get_tokenizer(a.data)
    model=v5.load_reader(v5.reader_snapshot(),a.rank,torch.float16)
    v5.load_adapter(model,load_file(str(a.data/"adapter_model.safetensors"),device="cpu"))
    model.eval();model.gradient_checkpointing_disable();model.config.use_cache=True
    done=0;total=sum(len(qs) for p,qs in todo)
    for p,qs in todo:
        by=v7.paragraph_map(p)
        for q in qs:
            r,b,final,s,ids,msgs,links=inputs(a,p,q,by,tk,ps)
            # The base answer is reused only for an identical prompt. No answer text enters selection.
            cache={b["base"]["prompt_sha"]:b["base"]};preds={};generated=0
            for k in NEW:
                msg=msgs[k];h=v5.digest(v5.prompt_text(msg).encode())
                if h not in cache:cache[h]=v5.generate(model,tk,msg,device);generated+=1
                preds[k]=cache[h];check_pred(preds[k],msg,tk)
            qid=q["question_id"]
            v5.record(a.work/"focused/reader"/(qid+".json"),dict(plan_sha=ps,question_id=qid,paper_id=p["id"],
                **links,ids=ids,predictions=preds,fallback=fallback(preds["focus_top3"]),new_generations=generated))
            done+=1
            if done%20==0 or done==total:print(f"Focused reader GPU {a.rank}: {done}/{total}",flush=True)

def launch(a):
    import torch
    plan,ps=get_plan(a);out=a.work/"focused"
    if a.stage=="reader":v7.inventory(out,"rank")
    if progress(a.work)[a.stage]==len(plan["question_ids"]):
        v7.inventory(out,a.stage);snapshot(a.work);print(a.stage,"already complete");return
    workers=[];start=time.monotonic();last=start;log=start
    try:
        world=torch.cuda.device_count();check(world>0,"CUDA unavailable")
        for i in range(world):
            workers.append(subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--work",str(a.work),"--data",str(a.data),"--root",str(a.root),"--public",str(a.public),"--stage",a.stage,"--rank",str(i),"--world",str(world)]))
        while True:
            codes=[p.poll() for p in workers]
            if any(c not in (None,0) for c in codes):raise RuntimeError("Worker failed: "+str(codes))
            if all(c==0 for c in codes):break
            now=time.monotonic()
            if now-log>=60:print(progress(a.work),flush=True);log=now
            if now-last>=300:snapshot(a.work);last=now
            if now-start>=a.max_minutes*60:raise TimeoutError("Session budget reached. Download V7.1 resume.")
            time.sleep(5)
        v7.inventory(out,a.stage)
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:
            if p.poll() is None:
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        snapshot(a.work)

def coverage(ids,by,refs):
    # Evaluation only: exact whitespace-normalized paragraph matching; any reference text.
    gold={v5.white(t) for r in refs for t in r["text"] if v5.white(t)}
    if not gold:return None
    selected={v5.white(by[i]["text"]) for i in ids}
    return len(gold&selected)/len(gold)

def logical_cost(preds):
    unique={p["prompt_sha"]:p for p in preds}
    return len(unique),sum(p["seconds"] for p in unique.values()),sum(p["prompt_tokens"] for p in unique.values())

def score(a):
    plan,ps=get_plan(a);out=a.work/"focused"
    check(plan==focus_plan(a),"Changed focus or baseline plan")
    for stage in STAGES:v7.inventory(out,stage)
    # References only accessed by scoring after all predictions are complete.
    refs=v5.load(a.work/"dev_references.json");tk=v5.get_tokenizer(a.data)
    rows={k:[] for k in ARMS};fallback_count=0;new_calls=0
    for p in v5.load(a.work/"dev_questions.json"):
        by=v7.paragraph_map(p)
        for q in p["questions"]:
            qid=q["question_id"];r,b,final,s,ids,msgs,links=inputs(a,p,q,by,tk,ps)
            d=v5.cache_record(out/"reader"/(qid+".json"),ps,qid)
            check(d["paper_id"]==p["id"] and all(d[k]==v for k,v in links.items()) and d["ids"]==ids and set(d["predictions"])==set(NEW),"Focused prediction lineage mismatch")
            pred=d["predictions"]
            for k in NEW:check_pred(pred[k],msgs[k],tk)
            f=fallback(pred["focus_top3"]);check(f==d["fallback"],"Wrong fallback")
            fallback_count+=f;new_calls+=d["new_generations"]
            base_attempts=[b["base"]]+([b["expanded_attempt"]] if b["expanded_attempt"] is not None else [])
            predictions=dict(adaptive_base=final,base_mmr=b["base"],**pred,focus3_fallback=final if f else pred["focus_top3"])
            contexts=dict(adaptive_base=b["context_ids"],base_mmr=s["ids"],**ids,focus3_fallback=b["context_ids"] if f else ids["focus_top3"])
            attempts=dict(adaptive_base=base_attempts,base_mmr=[b["base"]],**{k:[pred[k]] for k in NEW},
                          focus3_fallback=[pred["focus_top3"]]+(base_attempts if f else []))
            for k in ARMS:
                row=v7.score_row(predictions[k]["answer"],refs[qid],qid,p["id"])
                calls,seconds,tokens=logical_cost(attempts[k])
                row.update(context_ids=contexts[k],context_text_coverage=coverage(contexts[k],by,refs[qid]),
                           final_prompt_tokens=predictions[k]["prompt_tokens"],logical_generation_calls=calls,
                           logical_generation_seconds=seconds,logical_prompt_tokens=tokens,selector_seconds=s["seconds"] if k.startswith("focus") else 0)
                rows[k].append(row)
    summary={}
    for k,rs in rows.items():
        summary[k]=v7.aggregate(rs)
        for key in ("final_prompt_tokens","logical_generation_calls","logical_generation_seconds","logical_prompt_tokens","selector_seconds"):
            summary[k]["mean_"+key]=float(np.mean([r[key] for r in rs]))
        summary[k]["mean_context_paragraphs"]=float(np.mean([len(r["context_ids"]) for r in rs]))
        values=[r["context_text_coverage"] for r in rs if r["context_text_coverage"] is not None]
        summary[k]["text_coverage_questions"]=len(values)
        summary[k]["mean_context_text_coverage_pct"]=100*float(np.mean(values)) if values else None
    check(abs(summary["adaptive_base"]["answer_f1"]-43.748726886803816)<1e-9,"V7 baseline F1 parity failed")
    comparisons={k+"_vs_adaptive_base":v5.paired(rows["adaptive_base"],rows[k]) for k in ARMS[1:]}
    for k,control in [("focus_top3","order_top3"),("focus_top3","base_mmr"),("focus_top5","base_mmr")]:
        comparisons[k+"_vs_"+control]=v5.paired(rows[control],rows[k])
    result=dict(protocol=protocol(),metrics=summary,paired_intervals_pp=comparisons,fallback_questions=fallback_count,
        actual_new_generation_calls=new_calls,baseline_parity=True,
        timing_note="Generation seconds estimated from cached per-prompt measurements; assumes reuse on identical prompts, excludes model loading/retrieval. Not real end-to-end latency.",
        coverage_note="Context recall against union of exact whitespace-normalized text references; not attributed evidence F1.")
    dest=a.work/"results";dest.mkdir(exist_ok=True)
    v5.record(dest/"summary.json",result);v5.record(dest/"scores.json",rows)
    target=a.work/"scientific_reader_v71_results.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in ("summary.json","scores.json"):z.write(dest/name,name)
        z.write(out/"plan.json","plan.json");z.write(a.work/"split_audit_v7.json","split_audit.json")
    print(json.dumps(result,indent=2),flush=True);print("Saved",target,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","baseline","lock","run","worker","score","snapshot","status"])
    for name in ("work","data","root","public"):parser.add_argument("--"+name,type=Path,required=True)
    for name in ("bundle","parent","selector","focus-resume"):parser.add_argument("--"+name,type=Path)
    parser.add_argument("--stage",choices=STAGES,default="rank")
    parser.add_argument("--rank",type=int,default=0);parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--max-minutes",type=float,default=540)
    a=parser.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.action=="prepare":prepare(a)
    elif a.action=="baseline":
        # A partial parent is not sufficient for an exact, cached-baseline comparison.
        # Reuse only verified complete V7 records; never silently rerun history.
        print("Verified baseline digest:",parent_digest(a),flush=True)
    elif a.action=="lock":lock(a)
    elif a.action=="run":launch(a)
    elif a.action=="worker":(rank_worker if a.stage=="rank" else reader_worker)(a)
    elif a.action=="score":score(a)
    elif a.action=="snapshot":snapshot(a.work)
    else:print("Baseline:",v7.progress(a.work/"dev"),"V7.1:",progress(a.work))
if __name__=="__main__":main()
