"""PaperLens V7: paired evidence/reader diagnostics on V6 calibration only.

The reader adapter, retriever and adaptive baseline remain frozen. Gold evidence
is supplied ONLY to explicitly labeled oracle arms. No reference answer text,
reference answer type or official test data is given to the reader.
"""
from __future__ import annotations
import argparse, collections, json, math, os, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
import scientific_benchmark_v5 as v5
import scientific_evidence_v6 as v6

V6_PLAN_SHA="6ca557787e679727972e49be71894bccb4da1a4335fee8bb93a48fe41532dd5b"
V6_QUESTIONS_SHA="c787bb3202044055d25842ea2f165f5558197f35a74e19b995878dc59eb97ce8"
V6_SHA="a71ddc7b4611632ec31c99fff67ecf9f9233360c3d56aa36379bf9c4a4ea3a26"
V5_SHA="668796e9d039ded417d869440f93aac49cf448e952c50ece157dc82a84cf496f"
N=509
GOLD_CAP=4096
GOLD_MAX=24
INTERVENTION_CAP=4352
STAGES=("retrieval","reader","diagnostic")
SYNTHESIS=("Before answering, silently identify precisely what information is requested. "
           "Check each supplied passage for complementary facts, compare them and combine facts when the question needs synthesis. "
           "For questions about methods or comparisons, state the key mechanism or distinction, and include any requested conditions or values. "
           "Use the shortest complete answer supported by the supplied text; do not output your reasoning, citations, or unsupported guesses. "
           "If the evidence does not support the requested answer, output exactly Unanswerable.")
ARMS=("adaptive_base","retrieved_synthesis","oracle_original","oracle_synthesis")

def check(x,message):v5.fail(x,message)
def protocol():
    return dict(version="7.0-diagnostic",scope="V6 calibration partition only: 141 papers / 509 questions; no confirmation/test",
        frozen_sources={"v5":V5_SHA,"v6":V6_SHA,"v6_completed_plan":V6_PLAN_SHA},
        arms=list(ARMS),
        primary="Paired original versus gold oracle on fully aligned, non-float reference subset; diagnostic only",
        secondary="Fixed synthesis instruction on exactly the baseline's final retrieved context; all calibration questions",
        oracle="Pick shortest fully alignable answerable text-only annotation by paragraph count, then source paragraph order; no answer labels or type enter prompt. Entire annotation must fit original 4096 token / 24 paragraph budget and synthesis instruction within 4352. Alternative references used only for scoring.",
        inference="Same V5 base model, exact epoch-1 adapter, NF4 FP16, greedy max 256 tokens; baseline may expand, other arms one call; no weights updated",
        synthesis_instruction=SYNTHESIS,gold_cap=GOLD_CAP,gold_max=GOLD_MAX,intervention_cap=INTERVENTION_CAP,
        note="Not a new held-out evaluation. Gold oracle is label-informed, not a guaranteed mathematical upper bound. No post-test tuning.")

def paper_inventory(papers):
    return {q["question_id"]:(p,q) for p in papers for q in p["questions"]}

def plan_check(a):
    p=v5.get_run_plan(a.work,a.work/"dev","dev")
    check(p["v7_sha"]==v5.sha(Path(__file__)),"Implementation changed")
    check(p["v6_sha"]==v5.sha(Path(v6.__file__))==V6_SHA,"V6 source differs")
    check(p["refs_sha"]==v5.sha(a.work/"dev_references.json"),"References changed")
    check(p["protocol_sha"]==v5.sha(a.work/"protocol_v7.json"),"Protocol changed")
    check(p["runtime"]==v5.runtime(),"Runtime differs from current V7 run; use same GPU type and packages")
    return p

def progress(out):
    return {n:len(list((out/n).glob("*.json"))) for n in STAGES}

def inventory(out,stage):
    expected=set(v5.load(out/"plan.json")["question_ids"])
    actual={p.stem for p in (out/stage).glob("*.json")}
    check(actual==expected,f"{stage} incomplete: {len(actual)}/{len(expected)}")

def reader_baseline(r,b):
    check(b["context_role"] in ("mmr","expanded"),"Wrong baseline context")
    expected=b["base"];role="mmr"
    expanded=b["expanded_attempt"]
    trigger=v5.abstains(expected) and r["contexts"]["expanded"]["prompt_sha"]!=r["contexts"]["mmr"]["prompt_sha"]
    check((expanded is not None)==trigger,"Missing or unexpected expansion attempt")
    if expanded is not None:
        check(v5.abstains(expected) and r["contexts"]["expanded"]["prompt_sha"]!=r["contexts"]["mmr"]["prompt_sha"],
              "Invalid expansion trigger")
        check(expanded["prompt_sha"]==r["contexts"]["expanded"]["prompt_sha"],"Invalid expanded prompt")
        if v5.valid_candidate(expanded):expected=expanded;role="expanded"
    check(b["base"]["prompt_sha"]==r["contexts"]["mmr"]["prompt_sha"],"Invalid MMR prompt")
    check(b["answer"]==expected["answer"] and b["context_role"]==role and b["context_ids"]==r["contexts"][role]["ids"],
          "Changed baseline policy")
    return expected

def source_reader(source):
    p=Path(source)
    if p.is_dir():
        return None,lambda n:(p/n).read_bytes()
    z=zipfile.ZipFile(p)
    return z,z.read

def import_v6(a,source):
    """Migrate ONLY calibration records to new plan; retain parent digests."""
    out=a.work/"dev";plan=v5.load(out/"plan.json");new_sha=v5.sha(out/"plan.json")
    qids=set(plan["question_ids"]);papers=paper_inventory(v5.load(a.work/"dev_questions.json"))
    z,read=source_reader(source);counts=collections.Counter()
    try:
        manifest=json.loads(read("resume_manifest.json"));files=manifest["files"]
        check(manifest["kind"]=="paperlens_v5_resume","Expected V6 development resume")
        raw=read("plan.json")
        check(v5.digest(raw)==files.get("plan.json")==V6_PLAN_SHA,"Resume belongs to a different V6 experiment")
        old=json.loads(raw)
        check(old["mode"]=="dev" and old["runtime"]==plan["runtime"],
              "V6 cache runtime differs. Use the original Kaggle environment, or set REUSE_V6=False to regenerate calibration.")
        old_qids=set(old["question_ids"])
        check(qids<=old_qids,"Calibration questions absent from V6 plan")
        if z is not None:
            check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())=={"resume_manifest.json",*files},"Wrong archive inventory")
        for n in files:
            parts=n.split("/")
            check(n=="plan.json" or (len(parts)==2 and parts[0] in ("retrieval","reader") and
                 parts[1].endswith(".json") and parts[1][:-5] in old_qids),"Unexpected V6 archive member")
        for qid in sorted(qids):
            rn=f"retrieval/{qid}.json";bn=f"reader/{qid}.json"
            if rn not in files:
                check(bn not in files,"Reader without retrieval");continue
            def read_record(n):
                b=read(n);check(v5.digest(b)==files[n],"V6 record checksum mismatch")
                obj=json.loads(b)
                check(obj["plan_sha"]==V6_PLAN_SHA and obj["question_id"]==qid and obj["paper_id"]==papers[qid][0]["id"],
                      "V6 record identity mismatch")
                return obj
            r=read_record(rn)
            rp=out/rn
            if not rp.exists():
                r["parent_record_sha"]=files[rn];r["plan_sha"]=new_sha;v5.record(rp,r);counts["retrieval"]+=1
            else:
                # Avoid attaching the historical reader to regenerated retrieval.
                if v5.load(rp).get("parent_record_sha")!=files[rn]:continue
            if bn in files and not (out/bn).exists():
                b=read_record(bn)
                check(b["retrieval_sha"]==files[rn],"Historical retrieval link mismatch")
                reader_baseline(r,b)
                b["parent_record_sha"]=files[bn];b["plan_sha"]=new_sha;b["retrieval_sha"]=v5.sha(rp)
                v5.record(out/bn,b);counts["reader"]+=1
    finally:
        if z is not None:z.close()
    print("Reused V6 calibration records:",dict(counts),"Current:",progress(out),flush=True)

def snapshot(work):
    out=work/"dev"
    if not (out/"plan.json").exists():return
    target=work/"scientific_reader_v7_resume.zip";tmp=target.with_suffix(".partial")
    paths=[out/"plan.json"]+sorted(p for stage in STAGES for p in (out/stage).glob("*.json"))
    hashes={}
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:
            n=p.relative_to(out).as_posix();b=p.read_bytes();hashes[n]=v5.digest(b);z.writestr(n,b)
        z.writestr("resume_manifest.json",json.dumps(dict(kind="paperlens_v7_resume",files=hashes)))
    os.replace(tmp,target)

def restore(work,source):
    out=work/"dev";qids=set(v5.load(out/"plan.json")["question_ids"])
    z,read=source_reader(source)
    try:
        m=json.loads(read("resume_manifest.json"));files=m["files"]
        check(m["kind"]=="paperlens_v7_resume" and files["plan.json"]==v5.sha(out/"plan.json"),"V7 resume plan mismatch")
        if z is not None:check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())=={"resume_manifest.json",*files},"Wrong V7 archive inventory")
        for n,h in files.items():
            parts=n.split("/")
            check(n=="plan.json" or (len(parts)==2 and parts[0] in STAGES and parts[1].endswith(".json") and parts[1][:-5] in qids),"Unexpected V7 archive member")
            b=read(n);check(v5.digest(b)==h,"Corrupted V7 member "+n)
            p=out/n
            if p.exists():check(v5.sha(p)==h,"Conflicting saved record "+n)
            else:
                p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".partial");tmp.write_bytes(b);os.replace(tmp,p)
    finally:
        if z is not None:z.close()
    print("Restored V7",progress(out),flush=True)

def prepare(a):
    check(v5.sha(Path(v5.__file__))==V5_SHA and v5.sha(Path(v6.__file__))==V6_SHA,"Frozen code changed")
    v5.stage_input(a.root,a.bundle,a.data)
    cfg=v5.load(a.data/"protocol.json")["dataset"]
    tar=v5.public_archive(a.root,a.public,cfg["train_dev_url"],cfg["train_dev_sha256"])
    raw=json.loads(v5.tar_member(tar,"qasper-dev-v0.3.json"))
    check(len(raw)==281,"Unexpected dev paper count")
    all_papers=v5.sanitized_papers(raw)
    # Exact V6 dev question inventory verified; confirmation references/answers are not extracted.
    tmp=a.work/"full_dev_inventory.partial"
    v5.record(tmp,all_papers)
    check(v5.sha(tmp)==V6_QUESTIONS_SHA,"Official dev inventory differs from completed V6")
    tmp.unlink()
    cal,confirm=v6.split_dev(raw)
    papers=[p for p in all_papers if p["id"] in cal]
    qidmap=paper_inventory(papers)
    check(len(cal)==141 and len(confirm)==140 and len(qidmap)==N and not cal&confirm,"Unexpected calibration split")
    refs={q["question_id"]:v6.refs(q) for pid in sorted(cal) for q in raw[pid]["qas"]}
    check(set(refs)==set(qidmap),"Missing calibration references")
    v5.record(a.work/"dev_questions.json",papers);v5.record(a.work/"dev_references.json",refs)
    v5.record(a.work/"protocol_v7.json",protocol())
    audit=dict(source_sha256=v5.sha(tar),v6_full_questions_sha=V6_QUESTIONS_SHA,calibration_papers=len(cal),
               calibration_questions=len(qidmap),confirmation_papers_excluded=len(confirm),
               confirmation_questions_excluded=1005-N,overlap_papers=0,official_test_loaded=False)
    v5.record(a.work/"split_audit_v7.json",audit)
    out=a.work/"dev";out.mkdir(exist_ok=True)
    plan=dict(mode="dev",manifest_sha=v5.INPUT_SHA,implementation_sha=V5_SHA,v6_sha=V6_SHA,
              v7_sha=v5.sha(Path(__file__)),questions_sha=v5.sha(a.work/"dev_questions.json"),
              question_ids=sorted(qidmap),runtime=v5.runtime(),refs_sha=v5.sha(a.work/"dev_references.json"),
              protocol_sha=v5.sha(a.work/"protocol_v7.json"),audit_sha=v5.sha(a.work/"split_audit_v7.json"))
    p=out/"plan.json"
    if p.exists():check(v5.load(p)==plan,"Existing V7 plan changed; use same runtime")
    else:v5.record(p,plan)
    if a.resume:restore(a.work,a.resume)
    if a.v6_resume:import_v6(a,a.v6_resume)
    snapshot(a.work)
    print("V7 split audit:",json.dumps(audit,indent=2),flush=True)
    print("Progress:",progress(out),flush=True)

def original_messages(question,by,ids):
    check(len(ids)==len(set(ids)) and set(ids)<=set(by),"Bad paragraph IDs")
    return v5.render(v5.system_messages(question),[by[i] for i in ids])

def synthesis(messages):
    return [{"role":"system","content":messages[0]["content"]+" "+SYNTHESIS},dict(messages[1])]

def oracle_ids(references,by,question,tk):
    """Return a whole, complete text reference only; no truncation or answer content."""
    lookup={}
    order={i:k for k,i in enumerate(by)}
    for i,p in by.items():lookup.setdefault(v5.white(p["text"]),i)
    possible=[];aligned=0;eligible=0
    for r in references:
        if r["kind"]=="none" or not r["text"] or r["evidence"]!=r["text"]:continue
        eligible+=1
        if any(v5.white(x) not in lookup for x in r["text"]):continue
        aligned+=1
        ids=sorted({lookup[v5.white(x)] for x in r["text"]},key=order.get)
        msg=original_messages(question,by,ids)
        if len(ids)<=GOLD_MAX and v5.count_tokens(tk,msg)<=GOLD_CAP and v5.count_tokens(tk,synthesis(msg))<=INTERVENTION_CAP:
            possible.append(ids)
    if not possible:
        return dict(ids=[],reason="no_complete_text_reference" if not eligible else "unmatched" if not aligned else "budget")
    ids=min(possible,key=lambda x:(len(x),tuple(order[i] for i in x)))
    return dict(ids=ids,reason="eligible")

def paragraph_map(p):
    return {i:dict(paragraph_id=i,text=t) for i,t in v6.paragraphs(p).items()}

def build_oracle_plan(a):
    refs=v5.load(a.work/"dev_references.json");tk=v5.get_tokenizer(a.data);result={}
    for p in v5.load(a.work/"dev_questions.json"):
        by=paragraph_map(p)
        for q in p["questions"]:result[q["question_id"]]=oracle_ids(refs[q["question_id"]],by,q["question"],tk)
    path=a.work/"oracle_plan.json"
    if path.exists():check(v5.load(path)==result,"Gold context plan changed")
    else:v5.record(path,result)
    print("Oracle eligibility:",dict(collections.Counter(r["reason"] for r in result.values())),flush=True)

def diagnostic_worker(a):
    import torch
    from safetensors.torch import load_file
    out=a.work/"dev";plan=v5.get_run_plan(a.work,out,"dev");ps=v5.sha(out/"plan.json")
    tk=v5.get_tokenizer(a.data);oracle=v5.load(a.work/"oracle_plan.json");osh=v5.sha(a.work/"oracle_plan.json")
    rank=a.rank;torch.cuda.set_device(rank);torch.manual_seed(v5.SEED)
    device=torch.device("cuda",rank);stage=out/"diagnostic";stage.mkdir(exist_ok=True)
    papers=v5.load(a.work/"dev_questions.json")[rank::a.world]
    pending=[(p,[q for q in p["questions"] if v5.cache_record(stage/(q["question_id"]+".json"),ps,q["question_id"]) is None]) for p in papers]
    pending=[(p,qs) for p,qs in pending if qs]
    if not pending:return
    model=v5.load_reader(v5.reader_snapshot(),rank,torch.float16)
    v5.load_adapter(model,load_file(str(a.data/"adapter_model.safetensors"),device="cpu"))
    model.eval();model.gradient_checkpointing_disable();model.config.use_cache=True
    done=0;total=sum(len(qs) for p,qs in pending)
    for p,qs in pending:
        by=paragraph_map(p)
        for q in qs:
            qid=q["question_id"];rp=out/"retrieval"/(qid+".json");bp=out/"reader"/(qid+".json")
            r=v5.cache_record(rp,ps,qid);b=v5.cache_record(bp,ps,qid)
            check(b["retrieval_sha"]==v5.sha(rp) and r["paper_id"]==b["paper_id"]==p["id"],"Baseline cache mismatch")
            base=reader_baseline(r,b)
            msg=v5.get_context_messages(q,by,r["contexts"][b["context_role"]],tk)
            # Same retrieved paragraphs and original question; no reference text/type supplied.
            smsg=synthesis(msg);check(v5.count_tokens(tk,smsg)<=INTERVENTION_CAP,"Synthesis context overflow")
            pred=dict(retrieved_synthesis=v5.generate(model,tk,smsg,device))
            ids=oracle[qid]["ids"]
            if ids:
                gmsg=original_messages(q["question"],by,ids)
                check(v5.count_tokens(tk,gmsg)<=GOLD_CAP,"Oracle overflow")
                pred["oracle_original"]=v5.generate(model,tk,gmsg,device)
                pred["oracle_synthesis"]=v5.generate(model,tk,synthesis(gmsg),device)
            v5.record(stage/(qid+".json"),dict(plan_sha=ps,question_id=qid,paper_id=p["id"],
                baseline_sha=v5.sha(bp),oracle_plan_sha=osh,predictions=pred))
            done+=1
            if done%20==0 or done==total:print(f"V7 diagnostic GPU {rank}: {done}/{total}",flush=True)

def launch(a):
    import torch
    plan_check(a);out=a.work/"dev"
    if a.stage!="retrieval":inventory(out,"retrieval")
    if a.stage=="diagnostic":inventory(out,"reader");build_oracle_plan(a)
    if progress(out)[a.stage]==N:
        inventory(out,a.stage);snapshot(a.work);print(a.stage,"already complete",flush=True);return
    workers=[];start=time.monotonic();last=start;log=start
    try:
        world=torch.cuda.device_count();check(world>0,"CUDA required")
        for rank in range(world):
            cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"worker","--work",str(a.work),
                "--data",str(a.data),"--root",str(a.root),"--public",str(a.public),
                "--stage",a.stage,"--rank",str(rank),"--world",str(world)]
            workers.append(subprocess.Popen(cmd))
        while True:
            codes=[p.poll() for p in workers]
            if any(c is not None and c!=0 for c in codes):raise RuntimeError("Worker failed: "+str(codes))
            if all(c==0 for c in codes):break
            now=time.monotonic()
            if now-log>=60:print(a.stage,progress(out),flush=True);log=now
            if now-last>=300:snapshot(a.work);last=now
            if now-start>=a.max_minutes*60:raise TimeoutError("Session budget reached; saved records")
            time.sleep(5)
        inventory(out,a.stage)
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:
            if p.poll() is None:
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        snapshot(a.work)

def score_row(answer,refs,qid,pid):
    types=sorted({r["kind"] for r in refs})
    unans=types==["none"];answerable="none" not in types;absent=v5.norm(answer)=="unanswerable"
    return dict(question_id=qid,paper_id=pid,answer=answer,
        answer_f1=max(v5.f1(answer,r["answer"]) for r in refs),
        exact_match=any(v5.norm(answer)==v5.norm(r["answer"]) for r in refs),
        type=types[0] if len(types)==1 else "mixed",reference_types=types,
        abstains=absent,false_abstention=absent and answerable,missed_abstention=not absent and unans,
        determinate=unans or answerable,empty=not v5.norm(answer))

def aggregate(rows):
    n=len(rows);check(n>0,"Empty metric cohort")
    det=sum(r["determinate"] for r in rows)
    result=dict(questions=n,papers=len({r["paper_id"] for r in rows}),
        answer_f1=100*float(np.mean([r["answer_f1"] for r in rows])),
        exact_match=100*float(np.mean([r["exact_match"] for r in rows])),
        false_abstentions=sum(r["false_abstention"] for r in rows),
        missed_abstentions=sum(r["missed_abstention"] for r in rows),
        empty=sum(r["empty"] for r in rows),abstentions=sum(r["abstains"] for r in rows),determinate=det,
        answerability_accuracy=100*(1-sum(r["false_abstention"] or r["missed_abstention"] for r in rows)/det) if det else None)
    result["by_fixed_type"]={t:dict(n=len(rs),f1=100*float(np.mean([r["answer_f1"] for r in rs])))
        for t in sorted({r["type"] for r in rows}) for rs in [[r for r in rows if r["type"]==t]]}
    return result

def score(a):
    plan_check(a);out=a.work/"dev";ps=v5.sha(out/"plan.json")
    for stage in STAGES:inventory(out,stage)
    build_oracle_plan(a);osh=v5.sha(a.work/"oracle_plan.json");oracle=v5.load(a.work/"oracle_plan.json")
    refs=v5.load(a.work/"dev_references.json");all_rows={arm:[] for arm in ARMS};diagnostics=[]
    tk=v5.get_tokenizer(a.data)
    papers=v5.load(a.work/"dev_questions.json");qi=paper_inventory(papers)
    pmap={p["id"]:paragraph_map(p) for p in papers}
    for qid in v5.load(out/"plan.json")["question_ids"]:
        rp=out/"retrieval"/(qid+".json");bp=out/"reader"/(qid+".json")
        r=v5.cache_record(rp,ps,qid);b=v5.cache_record(bp,ps,qid);d=v5.cache_record(out/"diagnostic"/(qid+".json"),ps,qid)
        check(b["retrieval_sha"]==v5.sha(rp) and d["baseline_sha"]==v5.sha(bp) and d["oracle_plan_sha"]==osh,"Prediction lineage mismatch")
        check(r["paper_id"]==b["paper_id"]==d["paper_id"],"Prediction paper mismatch")
        base=reader_baseline(r,b);ids=oracle[qid]["ids"]
        pred={"adaptive_base":base,**d["predictions"]}
        expected=set(ARMS if ids else ARMS[:2])
        check(set(pred)==expected,"Wrong prediction arms")
        paper,q=qi[qid];by=pmap[paper["id"]]
        check(paper["id"]==b["paper_id"],"Question paper mismatch")
        msg=v5.get_context_messages(q,by,r["contexts"][b["context_role"]],tk)
        messages={"adaptive_base":msg,"retrieved_synthesis":synthesis(msg)}
        if ids:
            g=original_messages(q["question"],by,ids);messages.update(oracle_original=g,oracle_synthesis=synthesis(g))
        for k,v in pred.items():
            m=messages[k]
            check(v["prompt_sha"]==v5.digest(v5.prompt_text(m).encode()) and v["prompt_tokens"]==v5.count_tokens(tk,m),
                  "Prediction prompt changed: "+qid+" "+k)
        byarm={k:score_row(v["answer"],refs[qid],qid,b["paper_id"]) for k,v in pred.items()}
        for k,v in byarm.items():all_rows[k].append(v)
        coverage=len(set(ids)&set(b["context_ids"]))/len(ids) if ids else None
        diagnostics.append(dict(question_id=qid,paper_id=b["paper_id"],oracle_eligible=bool(ids),
             oracle_reason=oracle[qid]["reason"],oracle_text_coverage_in_retrieved=coverage,
             answer_f1={k:v["answer_f1"] for k,v in byarm.items()},false_abstention={k:v["false_abstention"] for k,v in byarm.items()}))
    eligible={r["question_id"] for r in diagnostics if r["oracle_eligible"]}
    check(len(eligible)>0,"No eligible text oracle")
    matched={k:[r for r in v if r["question_id"] in eligible] for k,v in all_rows.items()}
    full={k:aggregate(all_rows[k]) for k in ARMS[:2]}
    comparison={k:aggregate(v) for k,v in matched.items()}
    paired={"retrieved_synthesis_vs_base_all":v5.paired(all_rows["adaptive_base"],all_rows["retrieved_synthesis"])}
    for k in ARMS[1:]:paired[k+"_vs_base_matched"]=v5.paired(matched["adaptive_base"],matched[k])
    paired["oracle_synthesis_vs_oracle_original"]=v5.paired(matched["oracle_original"],matched["oracle_synthesis"])
    eligible_rows=[r for r in diagnostics if r["oracle_eligible"]]
    counts=dict(
        eligible_questions=len(eligible),
        gold_reference_full_coverage=sum(r["oracle_text_coverage_in_retrieved"]==1 for r in eligible_rows),
        baseline_zero_oracle_positive=sum(r["answer_f1"]["adaptive_base"]==0 and r["answer_f1"]["oracle_original"]>0 for r in eligible_rows),
        baseline_false_abstention_oracle_recovers_answer=sum(r["false_abstention"]["adaptive_base"] and r["answer_f1"]["oracle_original"]>0 for r in eligible_rows),
        oracle_false_abstentions=sum(r["false_abstention"]["oracle_original"] for r in eligible_rows),
        baseline_zero_with_full_reference_coverage=sum(r["answer_f1"]["adaptive_base"]==0 and r["oracle_text_coverage_in_retrieved"]==1 for r in eligible_rows))
    summary=dict(scope="V6 calibration only; not official test or V6 confirmation",
        full_calibration=full,matched_oracle_subset=comparison,paired_intervals_pp=paired,
        oracle_eligibility=dict(collections.Counter(r["oracle_reason"] for r in diagnostics)),diagnostics=counts,
        note="Oracle uses gold evidence, not reference answers. Eligibility conditions restrict matched comparisons. Synthesis is a fixed prompt intervention, not a new training run.")
    report=a.work/"results";report.mkdir(exist_ok=True)
    v5.record(report/"summary.json",summary);v5.record(report/"scores.json",all_rows);v5.record(report/"diagnostics.json",diagnostics)
    target=a.work/"scientific_reader_v7_results.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(report.iterdir()):z.write(p,p.name)
        for name in ["protocol_v7.json","split_audit_v7.json","oracle_plan.json"]:z.write(a.work/name,name)
        z.write(out/"plan.json","plan.json")
    print(json.dumps(summary,indent=2),flush=True)
    print("Saved",target,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","run","worker","score","snapshot","status"])
    for name in ("work","data","root","public"):parser.add_argument("--"+name,type=Path,required=True)
    for name in ("bundle","v6-resume","resume"):parser.add_argument("--"+name,type=Path)
    parser.add_argument("--stage",choices=STAGES,default="retrieval")
    parser.add_argument("--rank",type=int,default=0);parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--max-minutes",type=float,default=540)
    a=parser.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.action=="prepare":prepare(a)
    elif a.action=="run":launch(a)
    elif a.action=="worker":
        if a.stage=="retrieval":v5.retrieval_worker(a.data,a.work,a.work/"dev","dev",a.rank,a.world)
        elif a.stage=="reader":v6.reader_worker(a)
        else:diagnostic_worker(a)
    elif a.action=="score":score(a)
    elif a.action=="snapshot":snapshot(a.work)
    else:print(progress(a.work/"dev"))
if __name__=="__main__":main()
