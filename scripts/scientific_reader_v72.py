"""PaperLens V7.2: cross-fitted candidate answer selection, no reader invocation."""
from __future__ import annotations
import argparse, collections, itertools, json, math, os, re, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import scientific_benchmark_v5 as v5
import scientific_evidence_v6 as v6
import scientific_reader_v7 as v7
import scientific_reader_v71 as v71

ARMS=("adaptive_base","focus_top3","focus_top5")
PARENT_PLAN="20c8b311bc8e25dc690327acc7b7db20603447ce8dda5a4cb35078a7bb3e7ffa"
PARENT_SRC="64ceae0dd59bb3513dae5c3d01e879362e5b9b31c440ae2000d5d8c7f8d34b6c"
PRED_SHA="33565de9697c0b7c7667043a3bf548d4e1d70b9ac1e35c21b5868901b78a9efe"
SCORE_SHA="d41121b6885bfd722910c0094a2fc9917bdf878837b4a2771cf90e8c896f9ae7"
FOLDS=5
ALPHA=10.0
MARGIN=.03
SEED=42
check=v7.check
canonical=v71.canonical
STRUCT=("is_base","is_top3","is_top5","abstain","empty","clipped","log_words","yes_no",
        "agree_mean","agree_max","agree_exact_fraction","both_other_abstain","question_answer_overlap")
LEX=("lex_best","lex_union","literal_span","numeric_coverage")
SUPPORT=("support_max","support_top3mean","support_mean","support_delta_top3mean",
         "query_top3_at_support","support_positive_fraction","support_context_top3mean","support_context_delta")
FEATURES=STRUCT+LEX+SUPPORT
MODELS={"oof_structure":STRUCT,"oof_lexical":STRUCT+LEX,"oof_full":FEATURES}

def protocol():
    return dict(version="7.2-candidate-verifier",scope="509 calibration questions, 141 papers; confirmation and official test excluded",
        candidates=list(ARMS),primary="oof_full vs adaptive_base",controls=["oof_structure","oof_lexical","agreement","oracle"],
        folds=FOLDS,seed=SEED,alpha=ALPHA,margin=MARGIN,
        model="Fold-training-only standardization; pairwise ridge regression of reference Answer F1 differences; no identifiers as features",
        evidence="Common union of initial MMR and final adaptive context, same paragraph pool for every answer; V6 frozen question-only and answer-aware logits; abstentions/empty answers mask answer-dependent features",
        selection="Original baseline unless best eligible alternate exceeds baseline predicted F1 by >0.03; abstention eligible; empty/token-limited alternates excluded; ties follow fixed candidate order",
        caveat="Cross-fitted development estimate, not independent confirmation. V6 relevance logits are not calibrated factual entailment. Oracle is diagnostic only. No Qwen generation or reader fine-tuning.")

def prep(a):
    check(v5.sha(Path(v71.__file__))==PARENT_SRC,"V7.1 source differs")
    check(a.focus_resume is not None,"Attach complete scientific_reader_v71_resume.zip")
    own_resume=a.resume
    v71.prepare(a)
    parent=v71.focus_plan(a);out=a.work/"focused"
    # Reconstruct exact V7.1 plan (including cached original retrieval/answers and V6 selector weights).
    v5.record(out/"plan.json",parent)
    check(v5.sha(out/"plan.json")==PARENT_PLAN,"V7.1 provenance mismatch: use the same V7 resume, V6 selector and runtime as completed run")
    v71.safe_restore(a.focus_resume,out,"paperlens_v71_resume",v71.STAGES,PARENT_PLAN)
    for stage in v71.STAGES:v7.inventory(out,stage)
    tk=v5.get_tokenizer(a.data)
    questions=[]
    for p in v5.load(a.work/"dev_questions.json"):
        by=v7.paragraph_map(p)
        for q in p["questions"]:
            qid=q["question_id"]
            r,b,final,s,ids,msgs,links=v71.inputs(a,p,q,by,tk,PARENT_PLAN)
            d=v5.cache_record(out/"reader"/(qid+".json"),PARENT_PLAN,qid)
            check(d["paper_id"]==p["id"] and all(d[k]==v for k,v in links.items()) and d["ids"]==ids and set(d["predictions"])==set(v71.NEW),"Reader lineage mismatch")
            for k in v71.NEW:v71.check_pred(d["predictions"][k],msgs[k],tk)
            # Shared verification pool, contains every candidate context. No annotated evidence.
            pool=list(dict.fromkeys(s["ids"]+b["context_ids"]))
            candidates={k:dict(answer=pred["answer"],clipped=bool(pred["hit_token_limit"]),ids=ctx,
                prompt_tokens=pred["prompt_tokens"])
                for k,pred,ctx in [(ARMS[0],final,b["context_ids"]),(ARMS[1],d["predictions"][ARMS[1]],ids[ARMS[1]]),(ARMS[2],d["predictions"][ARMS[2]],ids[ARMS[2]])]}
            check(pool and all(set(c["ids"])<=set(pool) for c in candidates.values()),"Invalid common evidence pool")
            questions.append(dict(question_id=qid,paper_id=p["id"],question=q["question"],
                paragraphs=[dict(id=i,text=by[i]["text"]) for i in pool],candidates=candidates))
    check(len(questions)==509 and len({q["question_id"] for q in questions})==509 and len({q["paper_id"] for q in questions})==141,"Unexpected cohort")
    check(pred_digest(questions)==PRED_SHA,"Candidate predictions differ from completed V7.1 results")
    v5.record(a.work/"candidates.json",questions)
    plan=dict(question_ids=sorted(q["question_id"] for q in questions),parent_plan=PARENT_PLAN,
        candidates_sha=v5.sha(a.work/"candidates.json"),predictions_sha=PRED_SHA,protocol=protocol(),
        source_sha=v5.sha(Path(__file__)),selector=v71.selector_hashes(a.work/"selector"),runtime=v5.runtime())
    path=a.work/"verification/plan.json"
    if path.exists():check(v5.load(path)==plan,"Changed V7.2 plan")
    else:v5.record(path,plan)
    if own_resume:v71.safe_restore(own_resume,path.parent,"paperlens_v72_resume",("features",),v5.sha(path))
    print("Verified all 509 cached questions and 1,527 answer candidates. No reader weights downloaded.",flush=True)
    snapshot(a.work)

def pred_digest(questions):
    return canonical(sorted((k,q["paper_id"],q["question_id"],q["candidates"][k]["answer"],q["candidates"][k]["ids"])
                            for q in questions for k in ARMS))

def load_plan(a):
    path=a.work/"verification/plan.json";p=v5.load(path)
    check(p["source_sha"]==v5.sha(Path(__file__)) and p["protocol"]==protocol() and p["parent_plan"]==PARENT_PLAN,"Changed V7.2 code or plan")
    check(p["candidates_sha"]==v5.sha(a.work/"candidates.json"),"Changed candidate inventory")
    check(p["selector"]==v71.selector_hashes(a.work/"selector"),"Changed selector")
    return p,v5.sha(path)

def snap_count(work):
    return len(list((work/"verification/features").glob("*.json")))

def snapshot(work):
    out=work/"verification";plan=out/"plan.json"
    if not plan.exists():return
    target=work/"scientific_reader_v72_resume.zip";tmp=target.with_suffix(".partial")
    hashes={}
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in [plan]+sorted((out/"features").glob("*.json")):
            n=p.relative_to(out).as_posix();raw=p.read_bytes();hashes[n]=v5.digest(raw);z.writestr(n,raw)
        z.writestr("resume_manifest.json",json.dumps(dict(kind="paperlens_v72_resume",files=hashes)))
    os.replace(tmp,target)

def overlap(a,b):
    return len(a&b)/len(a) if a else 0.

def topmean(values,n=3):
    return float(np.mean(sorted(values,reverse=True)[:n])) if len(values) else 0.

def numeric(text):
    return set(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?",text))

def eligible(c):
    return bool(v5.norm(c["answer"])) and not c["clipped"]

def feature_rows(q,query_logits,answer_logits):
    """Pure inference-time features; no labels or reference types."""
    texts=[p["text"] for p in q["paragraphs"]];pids=[p["id"] for p in q["paragraphs"]]
    check(len(pids)==len(set(pids))==len(query_logits)>0,"Invalid common pool")
    check(all(math.isfinite(x) for x in query_logits),"Nonfinite query logit")
    tokens=[v5.words(t) for t in texts];union=set().union(*tokens);qwords=v5.words(q["question"])
    nums=set().union(*(numeric(t) for t in texts))
    cand=q["candidates"];out={}
    for k in ARMS:
        c=cand[k];answer=c["answer"];norm=v5.norm(answer);words=v5.words(answer)
        others=[cand[j]["answer"] for j in ARMS if j!=k]
        abs_flag=norm=="unanswerable";empty=not norm
        agree=[v5.f1(answer,other) for other in others]
        x=dict(is_base=float(k==ARMS[0]),is_top3=float(k==ARMS[1]),is_top5=float(k==ARMS[2]),
            abstain=float(abs_flag),empty=float(empty),clipped=float(c["clipped"]),
            log_words=math.log1p(len(norm.split())),yes_no=float(norm in ("yes","no")),
            agree_mean=float(np.mean(agree)),agree_max=max(agree),
            agree_exact_fraction=float(np.mean([norm==v5.norm(other) for other in others])),
            both_other_abstain=float(all(v5.norm(other)=="unanswerable" for other in others)),
            question_answer_overlap=overlap(words,qwords))
        if abs_flag or empty:
            x.update({f:0. for f in LEX+SUPPORT})
            check(answer_logits[k] is None,"Abstention must not receive a support score")
        else:
            vals=answer_logits[k]
            check(len(vals)==len(pids) and all(math.isfinite(x) for x in vals),"Invalid support logits")
            diff=[a-b for a,b in zip(vals,query_logits)]
            chosen=sorted(range(len(vals)),key=lambda i:(-vals[i],i))[:3]
            source_ix=[i for i,pid in enumerate(pids) if pid in c["ids"]]
            normalized_span=" "+norm+" "
            x.update(lex_best=max(overlap(words,t) for t in tokens),lex_union=overlap(words,union),
                literal_span=float(any(normalized_span in " "+v5.norm(t)+" " for t in texts)),
                numeric_coverage=overlap(numeric(answer),nums),
                support_max=max(vals),support_top3mean=topmean(vals),support_mean=float(np.mean(vals)),
                support_delta_top3mean=float(np.mean([diff[i] for i in chosen])),
                query_top3_at_support=float(np.mean([query_logits[i] for i in chosen])),
                support_positive_fraction=float(np.mean([v>0 for v in vals])),
                support_context_top3mean=topmean([vals[i] for i in source_ix]),
                support_context_delta=topmean([diff[i] for i in source_ix]))
        check(set(x)==set(FEATURES) and all(math.isfinite(v) for v in x.values()),"Invalid feature row")
        out[k]=x
    return out

def feature_worker(a):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    plan,ps=load_plan(a);stage=a.work/"verification/features"
    items=v5.load(a.work/"candidates.json")[a.rank::a.world]
    todo=[q for q in items if v5.cache_record(stage/(q["question_id"]+".json"),ps,q["question_id"]) is None]
    if not todo:return
    device=torch.device("cuda",a.rank);torch.cuda.set_device(a.rank);torch.manual_seed(SEED)
    tok=AutoTokenizer.from_pretrained(a.work/"selector",local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(a.work/"selector",local_files_only=True).to(device).eval()
    for i,q in enumerate(todo,1):
        t=time.monotonic();texts=[p["text"] for p in q["paragraphs"]];scores={}
        # Reuse logits for identical candidate strings, plus masked question-only scoring.
        distinct=[""]+list(dict.fromkeys(c["answer"] for c in q["candidates"].values() if v5.norm(c["answer"]) not in ("","unanswerable")))
        pairs=[(answer,text) for answer in distinct for text in texts]
        flat=[]
        for start in range(0,len(pairs),32):
            chunk=pairs[start:start+32]
            inp=tok([v6.prompt(q["question"],ans) for ans,_ in chunk],[text for _,text in chunk],
                padding=True,truncation=True,max_length=v6.MAX_LEN,return_tensors="pt").to(device)
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
                flat.extend(model(**inp).logits.float().reshape(-1).cpu().tolist())
        for j,ans in enumerate(distinct):scores[ans]=flat[j*len(texts):(j+1)*len(texts)]
        vals={k:scores.get(c["answer"]) if v5.norm(c["answer"]) not in ("","unanswerable") else None for k,c in q["candidates"].items()}
        features=feature_rows(q,scores[""],vals)
        v5.record(stage/(q["question_id"]+".json"),dict(plan_sha=ps,question_id=q["question_id"],paper_id=q["paper_id"],
            candidate_sha=canonical(q),features=features,query_logits=scores[""],answer_logits=vals,seconds=time.monotonic()-t,pairs=len(pairs)))
        if i%25==0 or i==len(todo):print(f"Verifier GPU {a.rank}: {i}/{len(todo)}",flush=True)

def launch(a):
    import torch
    plan,_=load_plan(a);out=a.work/"verification"
    if snap_count(a.work)==len(plan["question_ids"]):
        v7.inventory(out,"features");snapshot(a.work);print("Features already complete");return
    workers=[];start=time.monotonic();last=start;log=start
    try:
        world=torch.cuda.device_count();check(world>0,"CUDA unavailable")
        for i in range(world):
            workers.append(subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"worker","--work",str(a.work),
                "--rank",str(i),"--world",str(world)]))
        while True:
            codes=[p.poll() for p in workers]
            if any(c not in (None,0) for c in codes):raise RuntimeError("Worker failed: "+str(codes))
            if all(c==0 for c in codes):break
            now=time.monotonic()
            if now-log>=60:print("Feature progress:",snap_count(a.work),flush=True);log=now
            if now-last>=300:snapshot(a.work);last=now
            if now-start>=a.max_minutes*60:raise TimeoutError("Session budget reached. Download V7.2 resume.")
            time.sleep(5)
        v7.inventory(out,"features")
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:
            if p.poll() is None:
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        snapshot(a.work)

def folds_for(questions,n=FOLDS):
    # Assign whole papers, seeded and greedily balance question counts.
    counts=collections.Counter(q["paper_id"] for q in questions)
    check(len(counts)>=n,"Not enough papers")
    papers=sorted(counts);rng=np.random.default_rng(SEED);rng.shuffle(papers)
    papers.sort(key=lambda p:-counts[p]);sizes=[0]*n;assignment={}
    for paper in papers:
        fold=min(range(n),key=lambda i:(sizes[i],i));assignment[paper]=fold;sizes[fold]+=counts[paper]
    return assignment

def matrix(q,fields):
    return np.array([[q["features"][k][f] for f in fields] for k in ARMS],dtype=np.float64)

def fit_ranker(train,fields):
    """Pairwise ridge on candidate score differences. Fit scalers on training papers only."""
    check(train,"No fit rows")
    x=np.concatenate([matrix(q,fields) for q in train],axis=0)
    center=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1.
    dx=[];dy=[]
    for q in train:
        z=(matrix(q,fields)-center)/scale
        for i,j in itertools.combinations(range(len(ARMS)),2):
            dx.append(z[i]-z[j]);dy.append(q["labels"][ARMS[i]]-q["labels"][ARMS[j]])
    dx=np.asarray(dx);dy=np.asarray(dy)
    coef=np.linalg.solve(dx.T@dx+ALPHA*np.eye(dx.shape[1]),dx.T@dy)
    return dict(fields=list(fields),center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),
        alpha=ALPHA,margin=MARGIN,training_papers=len({q["paper_id"] for q in train}),training_questions=len(train))

def predict(rank,q):
    x=(matrix(q,rank["fields"])-np.asarray(rank["center"]))/np.asarray(rank["scale"])
    return dict(zip(ARMS,(x@np.asarray(rank["coef"])).tolist()))

def choose(q,scores,margin=MARGIN):
    check(set(scores)==set(ARMS) and all(math.isfinite(s) for s in scores.values()),"Invalid candidate scores")
    elig=[k for k in ARMS[1:] if eligible(q["candidates"][k])]
    if not elig:return ARMS[0]
    best=max(elig,key=lambda k:scores[k]) # stable ties
    return best if scores[best]>scores[ARMS[0]]+margin else ARMS[0]

def agreement(q):
    # Change original only if both focused alternatives produce same normalized valid answer.
    c=q["candidates"];a,b=c[ARMS[1]],c[ARMS[2]]
    if eligible(a) and eligible(b) and v5.norm(a["answer"])==v5.norm(b["answer"])!=v5.norm(c[ARMS[0]]["answer"]):return ARMS[1]
    return ARMS[0]

def crossfit(questions,fields,assign):
    result={};audit=[]
    for i in range(FOLDS):
        tr=[q for q in questions if assign[q["paper_id"]]!=i];va=[q for q in questions if assign[q["paper_id"]]==i]
        tp={q["paper_id"] for q in tr};vp={q["paper_id"] for q in va}
        check(va and not tp&vp,"Paper overlap")
        model=fit_ranker(tr,fields)
        for q in va:
            scores=predict(model,q);result[q["question_id"]]=dict(arm=choose(q,scores),scores=scores,fold=i)
        audit.append(dict(fold=i,train_papers=len(tp),validation_papers=len(vp),train_questions=len(tr),validation_questions=len(va),
            overlap_papers=0,training_papers_sha=canonical(sorted(tp)),validation_papers_sha=canonical(sorted(vp))))
    check(len(result)==len(questions),"Missing OOF predictions")
    return result,audit

def score(a):
    plan,ps=load_plan(a);out=a.work/"verification";v7.inventory(out,"features")
    questions=v5.load(a.work/"candidates.json")
    check(pred_digest(questions)==PRED_SHA,"Changed candidates")
    refs=v5.load(a.work/"dev_references.json") # only after feature records are complete
    pairs=0;seconds=0.;score_rows={}
    for q in questions:
        qid=q["question_id"];d=v5.cache_record(out/"features"/(qid+".json"),ps,qid)
        check(d["paper_id"]==q["paper_id"] and d["candidate_sha"]==canonical(q),"Stale feature record")
        check(d["features"]==feature_rows(q,d["query_logits"],d["answer_logits"]),"Feature reconstruction mismatch")
        pairs+=d["pairs"];seconds+=d["seconds"]
        q["features"]=d["features"]
        score_rows[qid]={k:v7.score_row(q["candidates"][k]["answer"],refs[qid],qid,q["paper_id"]) for k in ARMS}
        q["labels"]={k:score_rows[qid][k]["answer_f1"] for k in ARMS}
    check(canonical(sorted((k,q["paper_id"],q["question_id"],q["labels"][k]) for q in questions for k in ARMS))==SCORE_SHA,"Reference metric parity failed")
    assign=folds_for(questions);outcomes={};audit=None;models={}
    for name,fields in MODELS.items():
        outcomes[name],audit=crossfit(questions,fields,assign)
        models[name]=fit_ranker(questions,fields) # candidate for future untouched confirmation, not evaluated in sample
    picks={k:{q["question_id"]:k for q in questions} for k in ARMS}
    picks["agreement"]={q["question_id"]:agreement(q) for q in questions}
    # Unconstrained candidate oracle, label-dependent diagnostic, not a deployable score.
    picks["oracle"]={q["question_id"]:max(ARMS,key=lambda k:q["labels"][k]) for q in questions}
    for name,result in outcomes.items():picks[name]={qid:r["arm"] for qid,r in result.items()}
    rows={name:[dict(score_rows[q["question_id"]][p[q["question_id"]]],selected_arm=p[q["question_id"]]) for q in questions] for name,p in picks.items()}
    base=rows[ARMS[0]];summary={}
    for name,rs in rows.items():
        summary[name]=dict(v7.aggregate(rs),selection_counts=dict(collections.Counter(r["selected_arm"] for r in rs)),
                           switched_from_baseline=sum(r["selected_arm"]!=ARMS[0] for r in rs))
    comparisons={k+"_vs_adaptive_base":v5.paired(base,rs) for k,rs in rows.items() if k!=ARMS[0]}
    for k in ("oof_structure","oof_lexical"):
        comparisons["oof_full_vs_"+k]=v5.paired(rows[k],rows["oof_full"])
    # Full fit export includes all alternatives; no automatic winner or confirmation claims.
    dest=a.work/"results";dest.mkdir(exist_ok=True)
    result=dict(protocol=protocol(),metrics=summary,paired_intervals_pp=comparisons,fold_audit=audit,
        verification_pairs=pairs,verification_worker_seconds=seconds,reader_generation_calls=0,
        baseline_parity=True,selector_checkpoint_sha=plan["selector"]["model.safetensors"],
        note="Intervals bootstrap fixed OOF predictions by paper; do not incorporate refit uncertainty. Development only. Future policy requires frozen confirmation. No end-to-end inference latency claim.")
    v5.record(dest/"summary.json",result);v5.record(dest/"scores.json",rows);v5.record(dest/"oof_predictions.json",outcomes)
    v5.record(dest/"fold_assignments.json",assign)
    v5.record(dest/"candidate_rankers.json",dict(models=models,protocol=protocol(),plan_sha=ps,feature_names=list(FEATURES),status="calibration_fit_unconfirmed"))
    target=a.work/"scientific_reader_v72_results.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(dest.glob("*.json")):z.write(p,p.name)
        z.write(out/"plan.json","plan.json");z.write(a.work/"split_audit_v7.json","split_audit.json")
    print(json.dumps(result,indent=2),flush=True);print("Saved",target,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","run","worker","score","snapshot","status"])
    p.add_argument("--work",type=Path,required=True)
    for name in ("data","root","public","bundle","parent","selector","focus-resume","resume"):p.add_argument("--"+name,type=Path)
    p.add_argument("--max-minutes",type=float,default=540);p.add_argument("--rank",type=int,default=0);p.add_argument("--world",type=int,default=1)
    a=p.parse_args();a.work.mkdir(exist_ok=True,parents=True)
    if a.action=="prepare":prep(a)
    elif a.action=="run":launch(a)
    elif a.action=="worker":feature_worker(a)
    elif a.action=="score":score(a)
    elif a.action=="snapshot":snapshot(a.work)
    else:print("Completed verification features:",snap_count(a.work),"/509")
if __name__=="__main__":main()
