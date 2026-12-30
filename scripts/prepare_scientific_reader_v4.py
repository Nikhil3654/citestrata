"""Build V4 training data from real, paper-local retrieval (never dev labels)."""
import argparse, importlib.metadata, json, math, os, shutil, subprocess, sys, time, zipfile
from collections import Counter
from pathlib import Path
from scientific_reader_v4_common import *

def preflight(data):
    m=verify_folder(data,INPUT_MANIFEST,INPUT_FILES,INPUT_SHA)
    fail(m["revision"]==QASPER,"Corpus revision mismatch")
    groups,dev=group_sets(load(data/"original_manifest.json"))
    papers=rows(data/"papers.jsonl");labels=index(rows(data/"labels.jsonl"))
    qs=index([q for p in papers for q in p["questions"]])
    fail(set(qs)==set(labels) and len(qs)==1802,"Question inventory mismatch")
    fail(Counter(q["split"] for q in qs.values())=={"train":1619,"validation":183},"Wrong question splits")
    for p in papers:
        pid=p["paper_id"];split=p["split"]
        fail(pid in groups[split] and pid not in dev,"Paper cross-split contamination")
        chunks=index(p["chunks"],"chunk_id");fail(bool(chunks),"Empty paper")
        by_id={c["paragraph_id"]:c["original_paragraph"] for c in chunks.values()}
        for q in p["questions"]:
            l=labels[q["question_id"]]
            fail(all(l[k]==q[k] for k in ("paper_id","question_id","split","question")) and q["paper_id"]==pid and q["split"]==split,"Question identity mismatch")
            fail(set(l["gold_ids"])<=set(by_id),"Gold paragraph missing from paper")
            for k in ("replay","control"):
                r=l[k];fail(all(r[x]==l[x] for x in ("paper_id","question_id","answer","answer_type")),"Original target mismatch")
                fail(r["messages"][-1]=={"role":"assistant","content":l["answer"]},"Target/message mismatch")
            fail(bool(l["gold_ids"])==(l["answer_type"]!="none"),"Invalid support label")
    dm=index(rows(data/"dev_mmr.jsonl"));refs=index(rows(data/"references.jsonl"))
    fail(len(dm)==253 and set(dm)==set(refs) and set(dm).isdisjoint(qs),"Dev question leakage")
    for q,r in dm.items():
        fail(r["paper_id"] in dev and r["paper_id"]==refs[q]["paper_id"],"Wrong dev paper")
        fail(digest(prompt_text(r["messages"]).encode())==r["prompt_sha"],"Changed development prompt")
    print("Verified 1,619 training / 183 inner-validation questions; 253 excluded dev questions.",flush=True)
    return papers,labels

def selected(papers,smoke):
    if not smoke:return papers
    return [p for s in ("train","validation") for p in sorted((x for x in papers if x["split"]==s),key=lambda p:digest(p["paper_id"].encode()))[:4]]

def predictor(rank):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    tok=AutoTokenizer.from_pretrained(RERANK,revision=RERANK_REV,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(RERANK,revision=RERANK_REV,device_map={"":rank},torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16))
    model.eval()
    yes,no=(tok.encode(x,add_special_tokens=False) for x in ("yes","no"))
    fail(len(yes)==len(no)==1,"Wrong reranker token IDs")
    prefix=tok.encode('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
    suffix=tok.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
    def predict(q,passages):
        response=[]
        query=tok.encode(f'<Instruct>: Given a scientific question, retrieve relevant evidence passages that answer the question.\n<Query>: {q}\n<Document>: ',add_special_tokens=False)
        room=1024-len(prefix)-len(suffix)-len(query);fail(room>0,"Query too long")
        for start in range(0,len(passages),8):
            enc=[prefix+query+tok.encode(p,add_special_tokens=False)[:room]+suffix for p in passages[start:start+8]]
            inputs=tok.pad({"input_ids":enc},padding=True,return_tensors="pt").to(model.get_input_embeddings().weight.device)
            with torch.inference_mode():
                logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
            response.extend((logits[:,yes[0]]-logits[:,no[0]]).cpu().tolist())
        fail(all(math.isfinite(x) for x in response),"Nonfinite reranker score")
        return response
    return predict

def worker(a):
    import torch,faiss,numpy as np
    from sentence_transformers import SentenceTransformer
    torch.cuda.set_device(a.rank)
    path=a.out/f"rank{a.rank}.jsonl"
    papers=selected(rows(a.data/"papers.jsonl"),a.smoke)[a.rank::a.world]
    done=read_cache(path,repair=True)
    expected={q["question_id"] for p in papers for q in p["questions"]}
    fail(set(done)<=expected,"Resume contains unexpected question")
    if set(done)==expected:return
    emb=SentenceTransformer(EMBED,revision=EMBED_REV,device=f"cuda:{a.rank}")
    emb.max_seq_length=512
    predict=predictor(a.rank)
    def enc(ts):
        v=np.asarray(emb.encode(ts,batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False),dtype=np.float32)
        fail(v.ndim==2 and len(v)==len(ts) and np.isfinite(v).all(),"Invalid embeddings")
        return v
    for p in papers:
        todo=[q for q in p["questions"] if q["question_id"] not in done]
        if not todo:continue
        chunks=p["chunks"];v=enc([c["text"] for c in chunks]);idx=faiss.IndexFlatIP(v.shape[1]);idx.add(v)
        _,ix=idx.search(enc([q["question"] for q in todo]),min(80,len(chunks)))
        for q,inds in zip(todo,ix):
            cand=[chunks[int(i)] for i in inds]
            ids=[c["chunk_id"] for c in cand];scores=predict(q["question"],[c["text"] for c in cand])
            rec=dict(question_id=q["question_id"],paper_id=p["paper_id"],dense=ids,scores=dict(zip(ids,scores)))
            append_cache(path,rec);done[q["question_id"]]=rec
            print(f"GPU {a.rank}: {len(done)}/{len(expected)}",flush=True)

def cache_snapshot(out,world):
    path=out/"scientific_reader_v4_retrieval_resume.zip";tmp=path.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        z.write(out/"retrieval_plan.json","retrieval_plan.json")
        for i in range(world):
            p=out/f"rank{i}.jsonl"
            if p.is_file():
                raw=p.read_bytes();z.writestr(p.name,raw[:raw.rfind(b"\n")+1])
    os.replace(tmp,path)

def run_retrieval(a,papers):
    import torch
    fail(torch.cuda.is_available() and a.world in (1,2) and torch.cuda.device_count()>=a.world,"No actual CUDA GPU(s)")
    plan=dict(input_sha=INPUT_SHA,source={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("scientific_reader_v4_common.py")]},
        smoke=a.smoke,world=a.world,questions=sum(len(p["questions"]) for p in papers),
        embedding=EMBED,embedding_rev=EMBED_REV,reranker=RERANK,reranker_rev=RERANK_REV,
        depth=80,max_length=1024,batch=8,quantization="NF4 double quant FP16",
        runtime={x:importlib.metadata.version(x) for x in ("torch","transformers","sentence-transformers","faiss-cpu","bitsandbytes","accelerate")},
        gpus=[torch.cuda.get_device_name(i) for i in range(a.world)])
    pf=a.out/"retrieval_plan.json"
    if a.resume:
        fail(not pf.exists(),"Restore into a new output directory or resume existing cache directly")
        with zipfile.ZipFile(a.resume) as z:
            fail(json.loads(z.read("retrieval_plan.json"))==plan,"Resume runtime or configuration mismatch")
            for n in ["retrieval_plan.json"]+[f"rank{i}.jsonl" for i in range(a.world)]:
                if n in z.namelist():(a.out/n).write_bytes(z.read(n))
    if pf.exists():fail(load(pf)==plan,"Cache incompatible with current run; use fresh output")
    else:record(pf,plan)
    procs=[]
    try:
        for r in range(a.world):
            command=[sys.executable,"-u",__file__,"worker","--data",str(a.data),"--out",str(a.out),"--world",str(a.world),"--rank",str(r)]
            if a.smoke:command.append("--smoke")
            procs.append(subprocess.Popen(command))
        while any(p.poll() is None for p in procs):
            fail(not any(p.poll() not in (None,0) for p in procs),"A worker failed. Cache retained.")
            cache_snapshot(a.out,a.world);time.sleep(30)
        fail(all(p.returncode==0 for p in procs),"A worker failed")
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        cache_snapshot(a.out,a.world)

def build_dataset(a,papers,labels,token=None):
    plan=load(a.out/"retrieval_plan.json")
    fail(plan["input_sha"]==INPUT_SHA and plan["smoke"]==a.smoke and plan["world"]==a.world and plan["questions"]==sum(len(p["questions"]) for p in papers),"Retrieval plan mismatch")
    tk=token or tokenizer(a.data)
    def count(msg):return len(tk.encode(prompt_text(msg),add_special_tokens=False).ids)
    def fits(r):return count(r["messages"][:2])+len(tk.encode(r["answer"],add_special_tokens=False).ids)+1<=3072 and len(tk.encode(r["answer"],add_special_tokens=False).ids)+1<=400
    cache={}
    for i in range(a.world):
        part=read_cache(a.out/f"rank{i}.jsonl")
        fail(not set(cache)&set(part),"Overlapping score cache")
        cache.update(part)
    fail(set(cache)=={q["question_id"] for p in papers for q in p["questions"]},"Incomplete retrieval")
    ctl=[];retr=[];val=[];audit=[]
    for p in papers:
        chunks=index(p["chunks"],"chunk_id")
        for q in p["questions"]:
            qid=q["question_id"];l=labels[qid];r=cache[qid]
            ids=r["dense"];scores=r["scores"]
            fail(r["paper_id"]==p["paper_id"] and len(ids)==len(set(ids))==min(80,len(chunks)) and set(ids)==set(scores) and set(ids)<=set(chunks) and all(math.isfinite(v) for v in scores.values()),"Invalid rank cache")
            system=l["replay"]["messages"][0]["content"]
            policy,ctx=choose_context(p,q,scores,ids,system,count)
            new,status=build_training_row(l,ctx,policy)
            if new and not fits(new):new=None;status="too_long"
            if q["split"]=="train":
                replay=l["replay"];fail(fits(replay),"Original replay over training limit")
                ctl.append(replay);retr.append(replay)
                if new:
                    control={**l["control"],"example_id":l["control"]["example_id"]+":v4_matched"}
                    fail(fits(control),"Original control over training limit")
                    ctl.append(control);retr.append(new)
            elif new:val.append(new)
            audit.append(dict(question_id=qid,paper_id=p["paper_id"],split=q["split"],answer_type=l["answer_type"],policy=policy,status=status,
                selected_ids=[x["paragraph_id"] for x in ctx["paragraphs"]],gold_ids=l["gold_ids"],prompt_tokens=ctx["prompt_tokens"]))
    fail(len(ctl)==len(retr) and (bool(val) or a.smoke),"Empty or mismatched training/validation")
    fail([(r["question_id"],r["answer"]) for r in ctl]==[(r["question_id"],r["answer"]) for r in retr],"Unmatched control")
    report=dict(smoke=a.smoke,counts=dict(control=len(ctl),retrieval=len(retr),validation=len(val)),
        support_by_split_type=[dict(split=s,answer_type=t,status=k,n=n) for (s,t,k),n in sorted(Counter((r["split"],r["answer_type"],r["status"]) for r in audit).items())],
        train_types=dict(Counter(r["answer_type"] for r in retr)),paired_views=len(retr)-sum(len(p["questions"]) for p in papers if p["split"]=="train"),
        validation_is_support_filtered=True)
    print(json.dumps(report,indent=2),flush=True)
    if a.smoke:
        record(a.out/"smoke_audit.json",report);return
    balanced=balance_train(retr);report["counts"]["balanced"]=len(balanced);report["balanced_types"]=dict(Counter(r["answer_type"] for r in balanced))
    folder=a.out/"dataset";folder.mkdir(exist_ok=True)
    for n,rs in [("train_control",ctl),("train_retrieval",retr),("train_balanced",balanced),("validation",val),("context_audit",audit)]:write_rows(folder/(n+".jsonl"),rs)
    record(folder/"dataset_audit.json",report)
    for n in DATA_FILES-{"train_control.jsonl","train_retrieval.jsonl","train_balanced.jsonl","validation.jsonl","context_audit.jsonl","dataset_audit.json","retrieval_plan.json"}:
        shutil.copyfile(a.data/n,folder/n)
    shutil.copyfile(a.out/"retrieval_plan.json",folder/"retrieval_plan.json")
    record(folder/DATA_MANIFEST,dict(kind="paperlens_reader_v4_dataset",parent_sha=INPUT_SHA,smoke=False,
        files={n:dict(size=(folder/n).stat().st_size,sha256=sha(folder/n)) for n in sorted(DATA_FILES)}))
    verify_folder(folder,DATA_MANIFEST,DATA_FILES)
    atomic_zip(a.out/"scientific_reader_v4_dataset.zip",folder,[DATA_MANIFEST,*sorted(DATA_FILES)])
    print("Exported",a.out/"scientific_reader_v4_dataset.zip",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["inspect","retrieve","worker","build","all"])
    p.add_argument("--root",default="/kaggle/input");p.add_argument("--bundle");p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--world",type=int,default=2);p.add_argument("--rank",type=int,default=0);p.add_argument("--resume");p.add_argument("--smoke",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.action=="worker":worker(a);return
    a.data,_=stage(a.root,a.bundle,a.data,INPUT_MANIFEST,INPUT_FILES,INPUT_SHA)
    papers,labels=preflight(a.data);papers=selected(papers,a.smoke)
    if a.action in ("retrieve","all"):run_retrieval(a,papers)
    if a.action in ("build","all"):build_dataset(a,papers,labels)
if __name__=="__main__":main()
