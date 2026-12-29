"""V6: answer-aware evidence attribution, official QASPER train/dev only.

Uses frozen, unchanged V5 retrieval and adaptive reader. The official test
archive and predictions are never loaded. Calibration and confirmation papers
are separated before fitting a citation policy.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, random, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import scientific_benchmark_v5 as v5

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
SEED = 42
EPOCHS = 3
BATCH_PER_GPU = 16
LR = 2e-5
MAX_LEN = 512
MASK_RATE = .25
# Candidate policy family fixed before any validation labels are scored.
POLICIES = tuple([("top",k) for k in (1,2,3,4,5,8)] +
                 [("margin",m) for m in (.5,1.,2.,3.,4.)])
MAX_EVIDENCE = 8

def check(x,msg): v5.fail(x,msg)
def write_jsonl(path, rows):
    with Path(path).open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")

def refs(q):
    # Official QASPER reference semantics; text evidence additionally filters
    # figure/table markers, not reference answers.
    out=[]
    for annotation in q["answers"]:
        a=annotation["answer"]
        if a["unanswerable"]:
            answer, kind, evidence = "Unanswerable", "none", []
        else:
            if a["extractive_spans"]: answer,kind=", ".join(a["extractive_spans"]),"extractive"
            elif a["free_form_answer"]: answer,kind=a["free_form_answer"],"abstractive"
            elif a["yes_no"] is not None: answer,kind=("Yes" if a["yes_no"] else "No"),"boolean"
            else: raise ValueError("Reference has no answer")
            evidence=a["evidence"]
        out.append(dict(answer=answer,kind=kind,evidence=evidence,
                        text=[x for x in evidence if "FLOAT SELECTED" not in x]))
    check(out,"No references")
    return out

def paragraphs(p):
    by={}
    for c in v5.source_chunks(p):
        by.setdefault(c["paragraph_id"],c["original_paragraph"])
    return by

def terms(s): return v5.words(s)
def lexical(q,answer,p):
    t=terms(p);a=terms(answer);u=terms(q)
    return len(t&u)/max(1,len(u)) + len(t&a)/max(1,len(a))

def split_dev(papers):
    ids=sorted(papers,key=lambda p:v5.digest(("paperlens-v6-split:"+str(p)).encode()))
    return set(ids[::2]),set(ids[1::2])

def build_training(train):
    rows=[];counts=collections.Counter()
    for p in v5.sanitized_papers(train):
        by=paragraphs(p)
        raw={q["question_id"]:q for q in train[p["id"]]["qas"]}
        for q in p["questions"]:
            qid=q["question_id"];reference=refs(raw[qid])
            # Avoid false negatives that match another accepted annotation.
            all_pos={v5.white(x) for r in reference for x in r["text"]}
            negatives=[i for i,x in by.items() if v5.white(x) not in all_pos]
            accepted=set()
            for r in reference:
                if r["kind"]=="none" or not r["text"]: continue
                positive={v5.white(x) for x in r["text"]}
                pos=[i for i,x in by.items() if v5.white(x) in positive]
                if not pos: counts["unmatched_reference"]+=1;continue
                sig=(v5.norm(r["answer"]),tuple(pos))
                if sig in accepted: continue
                accepted.add(sig)
                selected=sorted(negatives,key=lambda i:(-lexical(q["question"],r["answer"],by[i]),i))[:4]
                remaining=[i for i in negatives if i not in selected]
                rng=random.Random(v5.digest((qid+"|"+r["answer"]).encode()))
                rng.shuffle(remaining);selected+=remaining[:4]
                if not selected: continue
                counts["annotated_groups"]+=1
                for i in list(dict.fromkeys(pos+selected)):
                    label=int(i in pos)
                    rows.append(dict(paper_id=p["id"],question_id=qid,question=q["question"],answer=r["answer"],
                                     paragraph=by[i],label=label))
                    counts["positive" if label else "negative"]+=1
    check(counts["positive"]>0 and counts["negative"]>0,"No positive/negative training rows")
    return rows,dict(counts)

def protocol():
    return dict(version="6.0",scope="Official QASPER train/dev ONLY; never load official test",
        source="V5 adaptive reader frozen; citations restricted to answer-producing context",
        model=MODEL,revision=REVISION,epochs=EPOCHS,batch_per_gpu=BATCH_PER_GPU,lr=LR,
        max_length=MAX_LEN,answer_mask_rate=MASK_RATE,seed=SEED,
        training="Gold answer/text evidence supervision, alternate-reference positives excluded from negatives; 4 lexical + 4 random negatives",
        dev_split="Paper IDs sorted by SHA256('paperlens-v6-split:'+id), alternating calibration/confirmation",
        controls=["context_all","context_top3","lexical_top3","learned_question_only","answer_aware"],
        candidate_policies=list(POLICIES),max_evidence=MAX_EVIDENCE,
        selection="Maximize mean full Evidence F1 on calibration only; smaller mean citations, then policy index break ties",
        primary="Answer-aware versus all-context citation Evidence F1 on untouched confirmation papers; answers identical",
        caveat="Train gold answers but evaluate predicted answers; label alignment uses normalized whitespace. Question-only uses same mask-trained weights, not independently trained model.")

def prepare(a):
    v5.stage_input(a.root,a.bundle,a.data)
    cfg=v5.load(a.data/"protocol.json")["dataset"]
    path=v5.public_archive(a.root,a.public,cfg["train_dev_url"],cfg["train_dev_sha256"])
    train=json.loads(v5.tar_member(path,"qasper-train-v0.3.json"))
    dev=json.loads(v5.tar_member(path,"qasper-dev-v0.3.json"))
    tq,dq=v5.question_inventory(train),v5.question_inventory(dev)
    check(len(train)==888 and len(dev)==281 and len(tq)==2593 and len(dq)==1005,"Official train/dev inventory changed")
    check(set(train)==set(v5.load(a.data/"prior_ids.json")["paper_ids"]),"V5 training lineage mismatch")
    check(not set(train)&set(dev) and not set(tq)&set(dq),"Training/dev overlap")
    calibration,confirmation=split_dev(dev)
    sanitized=v5.sanitized_papers(dev)
    v5.record(a.work/"dev_questions.json",sanitized)
    # Separate labels from workers. Only score/calibration reads this file.
    references={q["question_id"]:refs(q) for p in dev.values() for q in p["qas"]}
    v5.record(a.work/"dev_references.json",references)
    tr,counts=build_training(train)
    write_jsonl(a.work/"selector_train.jsonl",tr)
    audit=dict(train_papers=len(train),train_questions=len(tq),dev_papers=len(dev),dev_questions=len(dq),
        train_dev_paper_overlap=0,train_dev_question_overlap=0,calibration_papers=sorted(calibration),
        confirmation_papers=sorted(confirmation),training_rows=len(tr),training_counts=counts,
        source_archive_sha256=v5.sha(path),official_test_loaded=False)
    v5.record(a.work/"split_audit_v6.json",audit)
    v5.record(a.work/"protocol_v6.json",protocol())
    plan=dict(mode="dev",manifest_sha=v5.INPUT_SHA,implementation_sha=v5.sha(Path(v5.__file__)),
        v6_sha=v5.sha(Path(__file__)),questions_sha=v5.sha(a.work/"dev_questions.json"),
        question_ids=sorted(dq),runtime=v5.runtime(),protocol_sha=v5.sha(a.work/"protocol_v6.json"),
        train_sha=v5.sha(a.work/"selector_train.jsonl"),references_sha=v5.sha(a.work/"dev_references.json"),
        audit_sha=v5.sha(a.work/"split_audit_v6.json"))
    out=a.work/"dev";out.mkdir(parents=True,exist_ok=True)
    if (out/"plan.json").exists():check(v5.load(out/"plan.json")==plan,"V6 plan changed; do not mix runs")
    else:v5.record(out/"plan.json",plan)
    if a.resume:v5.restore(out,a.resume)
    if a.checkpoint:
        target=a.work/"selector_training.pt"
        if target.exists():check(v5.sha(target)==v5.sha(a.checkpoint),"Conflicting training checkpoints")
        else:shutil.copyfile(a.checkpoint,target)
    print("V6 train/dev audit:",{k:v for k,v in audit.items() if not k.endswith("_papers")},flush=True)
    print("Calibration/confirmation papers:",len(calibration),len(confirmation),"Progress:",v5.progress(out),flush=True)

def get_plan(work):
    out=work/"dev"
    plan=v5.get_run_plan(work,out,"dev")
    check(plan["v6_sha"]==v5.sha(Path(__file__)),"V6 implementation mismatch")
    for filename,key in [("protocol_v6.json","protocol_sha"),("selector_train.jsonl","train_sha"),
                         ("dev_references.json","references_sha"),("split_audit_v6.json","audit_sha")]:
        check(v5.sha(work/filename)==plan[key],"Changed input "+filename)
    check(plan["runtime"]==v5.runtime(),"Runtime changed: use original GPU type and versions")
    return plan

def reader_worker(a):
    import torch
    from safetensors.torch import load_file
    out=a.work/"dev"
    v5.get_run_plan(a.work,out,"dev");plan_sha=v5.sha(out/"plan.json")
    rank=a.rank;torch.cuda.set_device(rank);torch.manual_seed(SEED)
    device=torch.device("cuda",rank);stage=out/"reader";stage.mkdir(parents=True,exist_ok=True)
    papers=v5.load(a.work/"dev_questions.json")[rank::a.world]
    pending=[(p,[q for q in p["questions"] if v5.cache_record(stage/(q["question_id"]+".json"),plan_sha,q["question_id"]) is None]) for p in papers]
    pending=[(p,qs) for p,qs in pending if qs]
    if not pending:return
    tk=v5.get_tokenizer(a.data)
    model=v5.load_reader(v5.reader_snapshot(),rank,torch.float16)
    v5.load_adapter(model,load_file(str(a.data/"adapter_model.safetensors"),device="cpu"))
    model.eval();model.gradient_checkpointing_disable();model.config.use_cache=True
    count=0;total=sum(len(qs) for p,qs in pending)
    for p,qs in pending:
        chunks=v5.paper_chunks(p)
        by={x["paragraph_id"]:dict(paragraph_id=x["paragraph_id"],text=x["original_paragraph"]) for x in chunks}
        for q in qs:
            qid=q["question_id"];rp=out/"retrieval"/(qid+".json")
            r=v5.cache_record(rp,plan_sha,qid)
            check(r is not None and r["paper_id"]==q["paper_id"],"Missing retrieval")
            ctx=v5.build_contexts({**q,"chunks":chunks,"orders":{"dense":r["dense_top80"]}},r["reranker_scores"],tk)
            check(ctx==r["contexts"],"Context reconstruction mismatch")
            base=v5.generate(model,tk,v5.get_context_messages(q,by,ctx["mmr"],tk),device)
            final=base;role="mmr";expanded=None
            if v5.abstains(base) and ctx["expanded"]["prompt_sha"]!=ctx["mmr"]["prompt_sha"]:
                expanded=v5.generate(model,tk,v5.get_context_messages(q,by,ctx["expanded"],tk),device)
                if v5.valid_candidate(expanded): final=expanded;role="expanded"
            v5.record(stage/(qid+".json"),dict(plan_sha=plan_sha,question_id=qid,paper_id=q["paper_id"],
                retrieval_sha=v5.sha(rp),answer=final["answer"],context_role=role,
                context_ids=ctx[role]["ids"],base=base,expanded_attempt=expanded))
            count+=1
            if count%20==0 or count==total:print(f"Dev reader GPU {rank}: {count}/{total}",flush=True)

def launch(a):
    import torch
    get_plan(a.work);out=a.work/"dev"
    if a.stage=="reader":v5.validate_inventory(out,"retrieval")
    if v5.progress(out)[a.stage]==1005:
        v5.validate_inventory(out,a.stage);print(a.stage,"already complete");return
    processes=[];start=time.monotonic();last=start;log=start
    try:
        world=torch.cuda.device_count();check(world>0,"CUDA required")
        for rank in range(world):
            cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"worker","--work",str(a.work),
                 "--data",str(a.data),"--root",str(a.root),"--public",str(a.public),
                 "--stage",a.stage,"--rank",str(rank),"--world",str(world)]
            processes.append(subprocess.Popen(cmd))
        while True:
            codes=[p.poll() for p in processes]
            if any(c is not None and c!=0 for c in codes):raise RuntimeError("Worker failed: "+str(codes))
            if all(c==0 for c in codes):break
            now=time.monotonic()
            if now-log>=60:print(a.stage,v5.progress(out),flush=True);log=now
            if now-last>=300:v5.snapshot(out,a.work/"scientific_evidence_v6_dev_resume.zip");last=now
            if now-start>=a.max_minutes*60:raise TimeoutError("Time budget reached; will preserve completed questions")
            time.sleep(5)
        v5.validate_inventory(out,a.stage)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            if p.poll() is None:
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        v5.snapshot(out,a.work/"scientific_evidence_v6_dev_resume.zip")

def prompt(q,answer):
    return "Question: "+q+"\nCandidate answer: "+(answer if answer else "[not supplied]")

def train_selector(a):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
    get_plan(a.work)
    plan_sha=v5.sha(a.work/"dev/plan.json");rows=v5.rows(a.work/"selector_train.jsonl")
    path=a.work/"selector_training.pt"
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    device=torch.device("cuda:0");ngpu=torch.cuda.device_count()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False).to(device)
    check(model.config.num_labels==1,"Expected single-logit model")
    net=torch.nn.DataParallel(model) if ngpu>1 else model
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    batch=BATCH_PER_GPU*ngpu
    steps=math.ceil(len(rows)/batch)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*EPOCHS*.1),steps*EPOCHS)
    scaler=torch.amp.GradScaler("cuda")
    history=[];start_epoch=0
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        check(state["plan_sha"]==plan_sha and state["batch"]==batch and state["model_revision"]==REVISION,
              "Incompatible training checkpoint: keep same GPU count")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]);scaler.load_state_dict(state["scaler"])
        history=state["history"];start_epoch=state["epochs"]
    # Weight negatives down instead of allowing the majority class to dominate.
    pos=sum(r["label"] for r in rows);weight=(len(rows)-pos)/pos
    lossfn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device))
    start=time.monotonic()
    for epoch in range(start_epoch,EPOCHS):
        rng=random.Random(SEED+epoch);order=list(range(len(rows)));rng.shuffle(order)
        # Epoch-specific seed makes resume from completed epochs reproducible up to CUDA arithmetic.
        torch.manual_seed(SEED+epoch);torch.cuda.manual_seed_all(SEED+epoch)
        total=0;seen=0
        model.train()
        for step,j in enumerate(range(0,len(order),batch),1):
            rs=[rows[i] for i in order[j:j+batch]]
            queries=[prompt(r["question"],"" if rng.random()<MASK_RATE else r["answer"]) for r in rs]
            inputs=tokenizer(queries,[r["paragraph"] for r in rs],padding=True,
                             truncation=True,max_length=MAX_LEN,return_tensors="pt").to(device)
            y=torch.tensor([r["label"] for r in rs],dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits=net(**inputs).logits.reshape(-1)
                loss=lossfn(logits.float(),y)
            check(torch.isfinite(loss).item(),"Nonfinite loss")
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=scale:scheduler.step()
            total+=loss.item()*len(rs);seen+=len(rs)
            if step%100==0:print(f"Selector epoch {epoch+1}/{EPOCHS} {step}/{steps}: loss={total/seen:.4f}",flush=True)
        history.append(dict(epoch=epoch+1,loss=total/seen,rows=seen))
        tmp=path.with_suffix(".partial")
        torch.save(dict(plan_sha=plan_sha,batch=batch,model_revision=REVISION,epochs=epoch+1,
                        model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(),history=history),tmp)
        os.replace(tmp,path);print("Saved training checkpoint",history[-1],flush=True)
        if time.monotonic()-start>=a.max_minutes*60 and epoch+1<EPOCHS:
            raise TimeoutError("Training session budget reached after completed epoch. Download selector_training.pt")
    folder=a.work/"selector_model";folder.mkdir(exist_ok=True)
    model.save_pretrained(folder,safe_serialization=True);tokenizer.save_pretrained(folder)
    v5.record(folder/"training.json",dict(plan_sha=plan_sha,history=history,checkpoint_sha=v5.sha(path),
                                        model=MODEL,revision=REVISION))
    with zipfile.ZipFile(a.work/"scientific_evidence_v6_selector.zip","w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(folder.iterdir()):
            if f.is_file():z.write(f,f.name)
    print("Selector complete:",history,flush=True)

def dev_candidates(a):
    """Reader output is frozen before reading development references."""
    get_plan(a.work);out=a.work/"dev";v5.validate_inventory(out,"reader");v5.validate_inventory(out,"retrieval")
    plan_sha=v5.sha(out/"plan.json")
    result=[]
    for p in v5.load(a.work/"dev_questions.json"):
        by=paragraphs(p)
        for q in p["questions"]:
            qid=q["question_id"];rp=out/"retrieval"/(qid+".json")
            r=v5.cache_record(rp,plan_sha,qid)
            pred=v5.cache_record(out/"reader"/(qid+".json"),plan_sha,qid)
            check(pred["retrieval_sha"]==v5.sha(rp) and pred["paper_id"]==r["paper_id"]==p["id"],
                  "Reader retrieval identity mismatch")
            check(pred["context_ids"]==r["contexts"][pred["context_role"]]["ids"],"Changed answer context")
            expected=pred["base"];role="mmr"
            if v5.abstains(expected) and v5.valid_candidate(pred["expanded_attempt"]):
                expected=pred["expanded_attempt"];role="expanded"
            check(pred["answer"]==expected["answer"] and pred["context_role"]==role,"Adaptive policy changed")
            ids=[] if v5.abstains(pred) or not v5.norm(pred["answer"]) else pred["context_ids"]
            result.append(dict(question_id=qid,paper_id=p["id"],question=q["question"],answer=pred["answer"],
                               candidates=[dict(id=i,text=by[i]) for i in ids]))
    check(len(result)==1005,"Incomplete dev")
    return result

def scores_for_candidates(a):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    result=dev_candidates(a);folder=a.work/"selector_model"
    info=v5.load(folder/"training.json")
    check(info["plan_sha"]==v5.sha(a.work/"dev/plan.json") and len(info["history"])==EPOCHS,"Incomplete selector")
    model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).to("cuda:0").eval()
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    if torch.cuda.device_count()>1:model=torch.nn.DataParallel(model)
    for condition in ("question_only","answer_aware"):
        # Flatten per-question groups and retain order for deterministic ties.
        pairs=[(r,k,c) for r in result for k,c in enumerate(r["candidates"])]
        for r in result:r[condition]=[None]*len(r["candidates"])
        for j in range(0,len(pairs),64):
            selected=pairs[j:j+64]
            inp=tokenizer([prompt(r["question"],r["answer"] if condition=="answer_aware" else "") for r,k,c in selected],
                [c["text"] for r,k,c in selected],padding=True,truncation=True,max_length=MAX_LEN,return_tensors="pt").to("cuda:0")
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
                values=model(**inp).logits.float().reshape(-1).cpu().tolist()
            for (r,k,c),value in zip(selected,values):
                check(math.isfinite(value),"Nonfinite evidence score");r[condition][k]=value
        print("Scored",condition,len(pairs),"pairs",flush=True)
    return result

def select(row,arm,policy=None):
    texts=[c["text"] for c in row["candidates"]]
    if arm=="context_all":return texts
    if arm=="context_top3":return texts[:3]
    if arm=="lexical_top3":
        return [texts[i] for i in sorted(range(len(texts)),key=lambda i:(-lexical(row["question"],row["answer"],texts[i]),i))[:3]]
    values=row["answer_aware" if arm=="answer_aware" else "question_only"]
    order=sorted(range(len(texts)),key=lambda i:(-values[i],i))
    if not order:return []
    typ,x=policy
    ids=order[:int(x)] if typ=="top" else [i for i in order if values[i]>=values[order[0]]-x][:MAX_EVIDENCE]
    return [texts[i] for i in ids]

def evidence_f1(pred,gold):
    if not pred and not gold:return 1.
    n=len(set(pred)&set(gold))
    return 2*n/(len(pred)+len(gold)) if n else 0.

def measures(row,selected,references):
    return dict(question_id=row["question_id"],paper_id=row["paper_id"],
        answer_f1=max(v5.f1(row["answer"],r["answer"]) for r in references),
        evidence_f1=max(evidence_f1(selected,r["evidence"]) for r in references),
        text_evidence_f1=max(evidence_f1(selected,r["text"]) for r in references),
        citations=len(selected))

def mean(rows,key):return float(np.mean([r[key] for r in rows]))
def choose(rows,refs,arm):
    scores=[]
    for i,policy in enumerate(POLICIES):
        values=[measures(r,select(r,arm,policy),refs[r["question_id"]]) for r in rows]
        scores.append(dict(policy=list(policy),evidence_f1=mean(values,"evidence_f1"),citations=mean(values,"citations"),index=i))
    best=max(scores,key=lambda x:(x["evidence_f1"],-x["citations"],-x["index"]))
    return best["policy"],scores

def compare(a):
    get_plan(a.work)
    # Score candidate pairs first, then lock that candidate file. No labels used by inference.
    path=a.work/"candidate_scores.json"
    identity=dict(plan_sha=v5.sha(a.work/"dev/plan.json"),
        selector_sha=v5.sha(a.work/"selector_model/model.safetensors"),
        reader_sha=v5.digest("".join(v5.sha(p) for p in sorted((a.work/"dev/reader").glob("*.json"))).encode()))
    if not path.exists():v5.record(path,dict(identity=identity,rows=scores_for_candidates(a)))
    cache=v5.load(path);check(cache["identity"]==identity,"Candidate scores belong to another model or reader run")
    candidates=cache["rows"]
    check(len(candidates)==1005 and len({r["question_id"] for r in candidates})==1005,"Candidate inventory mismatch")
    audit=v5.load(a.work/"split_audit_v6.json");cals=set(audit["calibration_papers"]);cons=set(audit["confirmation_papers"])
    calibration=[r for r in candidates if r["paper_id"] in cals];confirmation=[r for r in candidates if r["paper_id"] in cons]
    check(len(calibration)+len(confirmation)==1005 and not cals&cons,"Split membership mismatch")
    references=v5.load(a.work/"dev_references.json")
    # Calibration policy selection uses ONLY calibration references.
    calrefs={r["question_id"]:references[r["question_id"]] for r in calibration}
    policies={};search={}
    for arm in ("learned_question_only","answer_aware"):
        policies[arm],search[arm]=choose(calibration,calrefs,arm)
    locked=dict(policies=policies,calibration_search=search,candidate_sha=v5.sha(path),
                plan_sha=v5.sha(a.work/"dev/plan.json"))
    lock=a.work/"citation_policy.json"
    if lock.exists():check(v5.load(lock)==locked,"Calibration policy changed")
    else:v5.record(lock,locked)
    arms=protocol()["controls"]
    result={};per={};predictions={}
    for arm in arms:
        preds=[select(r,arm,policies.get(arm)) for r in confirmation]
        rows=[measures(r,p,references[r["question_id"]]) for r,p in zip(confirmation,preds)]
        per[arm]=rows;result[arm]=dict(questions=len(rows),papers=len(cons),answer_f1=100*mean(rows,"answer_f1"),
            evidence_f1=100*mean(rows,"evidence_f1"),text_evidence_f1=100*mean(rows,"text_evidence_f1"),
            mean_citations=mean(rows,"citations"))
        predictions[arm]=[dict(question_id=r["question_id"],predicted_answer=r["answer"],predicted_evidence=p)
                          for r,p in zip(confirmation,preds)]
    check(all(result[arm]["answer_f1"]==result["context_all"]["answer_f1"] for arm in arms),"Reader answers changed")
    # Reuse V5 paper-clustered bootstrap on the evidence metric.
    def evidence_rows(rs):return [{**r,"answer_f1":r["evidence_f1"]} for r in rs]
    intervals={arm:v5.paired(evidence_rows(per["context_all"]),evidence_rows(per[arm])) for arm in arms[1:]}
    conditioned=v5.paired(evidence_rows(per["learned_question_only"]),evidence_rows(per["answer_aware"]))
    summary=dict(scope="Official validation confirmation half ONLY, never test",calibration_questions=len(calibration),
                confirmation_questions=len(confirmation),arms=result,paired_evidence_intervals_pp=intervals,
                answer_conditioning_interval_pp=conditioned,policies=policies,protocol=protocol())
    report=a.work/"results";report.mkdir(exist_ok=True)
    v5.record(report/"summary.json",summary);v5.record(report/"scores.json",per)
    for arm,preds in predictions.items():write_jsonl(report/(arm+"_predictions.jsonl"),preds)
    export=a.work/"scientific_evidence_v6_results.zip"
    with zipfile.ZipFile(export,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(report.iterdir()):z.write(p,p.name)
        for f in ["split_audit_v6.json","protocol_v6.json","citation_policy.json"]:
            z.write(a.work/f,f)
        z.write(a.work/"dev/plan.json","plan.json")
        z.write(a.work/"selector_model/training.json","training.json")
    print(json.dumps(summary,indent=2),flush=True)
    print("Exported",export,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","train","run","worker","score","snapshot","status"])
    for name in ("work","data","root","public"):parser.add_argument("--"+name,type=Path,required=True)
    for name in ("bundle","resume","checkpoint"):parser.add_argument("--"+name,type=Path)
    parser.add_argument("--stage",choices=["retrieval","reader"],default="retrieval")
    parser.add_argument("--rank",type=int,default=0);parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--max-minutes",type=float,default=540)
    a=parser.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.action=="prepare":prepare(a)
    elif a.action=="train":train_selector(a)
    elif a.action=="run":launch(a)
    elif a.action=="worker":
        if a.stage=="retrieval":v5.retrieval_worker(a.data,a.work,a.work/"dev","dev",a.rank,a.world)
        else:reader_worker(a)
    elif a.action=="score":compare(a)
    elif a.action=="snapshot":v5.snapshot(a.work/"dev",a.work/"scientific_evidence_v6_dev_resume.zip")
    else:print(v5.progress(a.work/"dev"))
if __name__=="__main__":main()
