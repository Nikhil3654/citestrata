"""Rebuild the private V4.1 input bundle from existing, pinned V3/V4 artifacts."""
from __future__ import annotations
import argparse, json, zipfile, math
from collections import Counter
from pathlib import Path
from scientific_reader_v41_common import *

V3_MANIFEST_SHA="4e387a69db37440aac0cb172515ec36b80b9370295e4b4357f9f02779e98d810"

def archive(path):
    z=zipfile.ZipFile(path)
    fail(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"Invalid archive "+str(path))
    return z

def check_manifest(z,name,want):
    raw=z.read(name)
    fail(digest(raw)==want,"Changed source manifest: "+name)
    m=json.loads(raw)
    fail(set(z.namelist())==set(m["files"])|{name},"Unexpected source archive members")
    for file,info in m["files"].items():
        raw=z.read(file)
        fail(len(raw)==info["size"] and digest(raw)==info["sha256"],"Changed source file "+file)
    return m

def zr(z,name):
    return [json.loads(s) for s in z.read(name).splitlines() if s.strip()]

def ordered(paper_id,chunks,dense,scores):
    bychunk=index(chunks,"chunk_id")
    fail(len(dense)==len(set(dense))==min(80,len(chunks)) and set(dense)==set(scores)<=set(bychunk),"Invalid cached candidates")
    fail(all(c["paper_id"]==paper_id for c in chunks) and all(math.isfinite(v) for v in scores.values()),"Bad paper-local score")
    by_id,ranked=paragraphs({"chunks":chunks,"orders":{"dense":dense}},scores)
    order=policy_orders(by_id,ranked)["mmr_budget"]
    return by_id,order

def input_row(qid,pid,question,base_messages,base_ids,base_tokens,by_id,order,expected_sha=None):
    fail(base_ids and len(base_ids)<=10 and len(base_ids)==len(set(base_ids)) and set(base_ids)<=set(order),"Invalid base MMR IDs")
    fail([x for x in order if x in set(base_ids)]==base_ids,"Changed MMR order")
    fail(question_prefix(base_messages)=="Question: "+question.strip(),"Changed question")
    fail(render(base_messages,[by_id[i] for i in base_ids])==base_messages,"Changed base prompt")
    ps=digest(prompt_text(base_messages).encode())
    fail(expected_sha is None or ps==expected_sha,"Prompt SHA mismatch")
    fail(0<base_tokens<=BASE_CAP,"Original token budget mismatch")
    return dict(question_id=qid,paper_id=pid,question=question.strip(),base_messages=base_messages,base_ids=base_ids,
                base_prompt_sha=ps,base_tokens=base_tokens,mmr_paragraphs=[dict(paragraph_id=i,text=by_id[i]["text"]) for i in order])

def build(a):
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    with archive(a.v4_inputs) as vi,archive(a.v4_dataset) as vd,archive(a.v4_resume) as vr,archive(a.v3_inputs) as ei,archive(a.v3_results) as er:
        orig=check_manifest(vi,"reader_v4_manifest.json",V4_INPUT_SHA)
        check_manifest(vd,"reader_v4_dataset_manifest.json",V4_DATA_SHA)
        check_manifest(ei,"evidence_v3_manifest.json",V3_MANIFEST_SHA)
        fail(orig["revision"]==QASPER,"Wrong corpus revision")
        plan=json.loads(vr.read("retrieval_plan.json"))
        fail(vr.read("retrieval_plan.json")==vd.read("retrieval_plan.json") and not plan["smoke"] and plan["questions"]==1802
             and plan["embedding_rev"]==EMBED_REV and plan["reranker_rev"]==RERANK_REV and plan["input_sha"]==V4_INPUT_SHA,"Wrong V4 score cache")
        manifest=json.loads(vi.read("original_manifest.json"))
        groups,dev_group=group_sets(manifest)
        fail(vi.read("original_manifest.json")==vd.read("original_manifest.json"),"Original split mismatch")
        for n,h in (("adapter_model.safetensors",ADAPTER_SHA),("adapter_config.json",ADAPTER_CONFIG_SHA),("reader_tokenizer.json",TOKENIZER_SHA)):
            raw=vi.read(n);fail(digest(raw)==h and raw==vd.read(n),"Initial adapter/tokenizer drift")
            if n in ei.namelist():fail(raw==ei.read(n),"V3 adapter drift")
            (out/n).write_bytes(raw)
        (out/"original_manifest.json").write_bytes(vi.read("original_manifest.json"))
        pp=zr(vi,"papers.jsonl");labels=index(zr(vi,"labels.jsonl"));audit=index(zr(vd,"context_audit.jsonl"))
        cache={}
        for k in range(plan["world"]):
            part=index(zr(vr,f"rank{k}.jsonl"))
            expect={q["question_id"] for p in pp[k::plan["world"]] for q in p["questions"]}
            fail(set(part)==expect and not set(cache)&set(part),"Missing/duplicate retrieval cache row")
            cache.update(part)
        fail(set(cache)==set(labels)==set(audit),"V4 question inventory mismatch")
        cal=[];cr=[]
        for p in pp:
            if p["split"]!="validation":continue
            pid=p["paper_id"];fail(pid in groups["validation"],"Calibration paper leakage")
            for q in p["questions"]:
                qid=q["question_id"];l=labels[qid];c=cache[qid];u=audit[qid]
                fail(pid==l["paper_id"]==c["paper_id"]==u["paper_id"] and l["split"]==u["split"]=="validation"
                     and q["question"]==l["question"] and u["policy"]=="mmr_budget","Wrong validation context")
                fail(l["answer_type"]==u["answer_type"] and set(l["gold_ids"])==set(u["gold_ids"]),"Changed reference")
                by_id,order=ordered(pid,p["chunks"],c["dense"],c["scores"])
                template=l["replay"]["messages"][:2]
                fail(l["replay"]["messages"][-1]=={"role":"assistant","content":l["answer"]},"Changed validation target")
                base=render(template,[by_id[i] for i in u["selected_ids"]])
                row=input_row(qid,pid,q["question"],base,u["selected_ids"],u["prompt_tokens"],by_id,order)
                cal.append(row)
                cr.append(dict(question_id=qid,paper_id=pid,references=[{"answer":l["answer"],"type":l["answer_type"]}],gold_ids=l["gold_ids"],
                               base_status=u["status"]))
        fail(len(cal)==183 and Counter(r["references"][0]["type"] for r in cr)=={"extractive":110,"abstractive":32,"boolean":28,"none":13},"Wrong calibration inventory")
        # Development inputs come only from preexisting frozen V3 retrieval outputs.
        dpool=index(zr(ei,"candidate_pools.jsonl"));dscores=index(zr(ei,"qwen4b_scores.jsonl"))
        ctx=json.loads(er.read("contexts.json"));oldpred=json.loads(er.read("predictions.json"))["mmr_budget"]
        oldscore=index(json.loads(er.read("scores.json"))["mmr_budget"]);dm=index(zr(vi,"dev_mmr.jsonl"));refs=index(zr(ei,"references.jsonl"))
        fail(ei.read("references.jsonl")==vi.read("references.jsonl")==vd.read("references.jsonl"),"Changed dev references")
        fail(set(dpool)==set(dscores)==set(ctx)==set(oldpred)==set(oldscore)==set(dm)==set(refs) and len(dm)==253,"Missing dev record")
        fail(json.loads(vi.read("dev_mmr_baseline.json"))==oldpred==json.loads(vd.read("dev_mmr_baseline.json")),"Changed historical baseline")
        dev=[];dr=[]
        for qid,p in dpool.items():
            pid=p["paper_id"];r=refs[qid];b=ctx[qid]["mmr_budget"];m=dm[qid]
            fail(pid==r["paper_id"]==m["paper_id"] and pid in dev_group,"Dev paper mismatch")
            fail(b["messages"]==m["messages"] and b["prompt_tokens"]==m["prompt_tokens"] and b["prompt_sha"]==m["prompt_sha"]==oldpred[qid]["prompt_sha"],"V3 context mismatch")
            by_id,order=ordered(pid,p["chunks"],p["orders"]["dense"][:80],dscores[qid]["scores"])
            base_ids=[x["paragraph_id"] for x in b["paragraphs"]]
            fail([by_id[i] for i in base_ids]==b["paragraphs"],"V3 source text mismatch")
            dev.append(input_row(qid,pid,p["question"],b["messages"],base_ids,b["prompt_tokens"],by_id,order,b["prompt_sha"]))
            dr.append({**r,"base_has_text_gold":oldscore[qid]["has_text_gold"],"base_text_recall":oldscore[qid]["text_recall"]})
        fail(not {r["paper_id"] for r in cal}&{r["paper_id"] for r in dev} and not set(index(cal))&set(index(dev)),"Split leakage")
        for n,rs in (("calibration_inputs",cal),("calibration_refs",cr),("development_inputs",dev),("development_refs",dr)):
            write_rows(out/(n+".jsonl"),sorted(rs,key=lambda r:r["question_id"]))
        (out/"dev_mmr_baseline.json").write_bytes(vi.read("dev_mmr_baseline.json"))
    meta=dict(kind="paperlens_reader_v41_inputs",revision=QASPER,model=MODEL,model_revision=REV,
        source_sha256={"v4_inputs_manifest":V4_INPUT_SHA,"v4_dataset_manifest":V4_DATA_SHA,"v3_inputs_manifest":V3_MANIFEST_SHA,
                      "v4_resume":sha(a.v4_resume),"v3_results":sha(a.v3_results)},
        counts={"calibration_questions":len(cal),"calibration_papers":len({r["paper_id"] for r in cal}),
                "development_questions":len(dev),"development_papers":len({r["paper_id"] for r in dev})},
        note="Calibration includes every eligible inner-validation question; one original chosen human reference per question. Dev retains all original references.",
        files={n:dict(size=(out/n).stat().st_size,sha256=sha(out/n)) for n in sorted(FILES)})
    record(out/MANIFEST,meta)
    verify_folder(out,MANIFEST,FILES)
    atomic_zip(a.zip,out,[MANIFEST,*sorted(FILES)])
    print(json.dumps(meta,indent=2))
    print("Bundle SHA:",sha(out/MANIFEST),"ZIP:",a.zip)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("v4-inputs","v4-dataset","v4-resume","v3-inputs","v3-results","out","zip"):p.add_argument("--"+n,type=Path,required=True)
    build(p.parse_args())
