"""Matched V4 reader experiments. Always initialize from the same V1 adapter."""
import argparse,importlib.metadata,json,os,sys
from datetime import timedelta
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from scientific_reader_v4_common import *
import scientific_reader_v4_engine as E

def verify_dataset(data):
    m=verify_folder(data,DATA_MANIFEST,DATA_FILES)
    fail(m["kind"]=="paperlens_reader_v4_dataset" and m["parent_sha"]==INPUT_SHA and not m["smoke"],"Wrong/smoke dataset")
    fail(sha(data/INPUT_MANIFEST)==INPUT_SHA,"Wrong original input manifest")
    orig=load(data/INPUT_MANIFEST)
    for n in INPUT_FILES&DATA_FILES:fail(sha(data/n)==orig["files"][n]["sha256"],"Changed original file "+n)
    plan=load(data/"retrieval_plan.json")
    fail(not plan["smoke"] and plan["questions"]==1802 and plan["input_sha"]==INPUT_SHA and plan["embedding_rev"]==EMBED_REV and plan["reranker_rev"]==RERANK_REV,"Incorrect retrieval plan")
    groups,dev=group_sets(load(data/"original_manifest.json"))
    train={arm:rows(data/f"train_{arm}.jsonl") for arm in ARMS}
    val=rows(data/"validation.jsonl");audit=index(rows(data/"context_audit.jsonl"))
    fail(len(audit)==1802 and Counter(x["split"] for x in audit.values())=={"train":1619,"validation":183},"Incomplete retrieval audit")
    fail(len(set(map(len,train.values())))==1 and len(val)>0,"Mismatched arm sizes/empty validation")
    a,b=train["control"],train["retrieval"]
    keys=lambda rs:[(r["paper_id"],r["question_id"],r["answer"],r["answer_type"]) for r in rs]
    fail(keys(a)==keys(b),"Control and retrieval targets differ")
    fail(set(keys(train["balanced"]))<=set(keys(b)),"Balanced targets altered")
    for split,rs in [("train",train[x]) for x in ARMS]+[("validation",val)]:
        index(rs,"example_id")
        for r in rs:
            q=audit[r["question_id"]]
            fail(r["paper_id"] in groups[split] and r["paper_id"]==q["paper_id"] and q["split"]==split and r["answer_type"]==q["answer_type"],"Paper split mismatch")
            fail(r["messages"][-1]=={"role":"assistant","content":r["answer"]},"Changed answer")
            if r["variant"].startswith("retrieved_"):
                fail(q["status"]=="accepted" and set(q["gold_ids"])<=set(q["selected_ids"]) and [p["paragraph_id"] for p in r["chunks"]]==q["selected_ids"],"Invalid retrieved training context")
                if r["answer_type"]=="none":fail(r["answer"]=="Unanswerable" and not q["gold_ids"],"Invalid none")
    fail(len(set(r["question_id"] for r in a))==1619 and len(val)==sum(q["split"]=="validation" and q["status"]=="accepted" for q in audit.values()),"Question counts differ")
    prompts=rows(data/"dev_mmr.jsonl");refs=rows(data/"references.jsonl")
    dm=index(prompts);ref=index(refs);baseline=load(data/"dev_mmr_baseline.json")
    fail(set(dm)==set(ref)==set(baseline) and len(dm)==253 and not set(dm)&set(audit),"Dev contamination")
    for q,r in dm.items():
        fail(r["paper_id"] in dev and r["paper_id"]==ref[q]["paper_id"] and digest(prompt_text(r["messages"]).encode())==r["prompt_sha"]==baseline[q]["prompt_sha"],"Changed dev context")
    historical,_=E.score(baseline,refs)
    print("Verified arm sizes", {k:len(v) for k,v in train.items()},"validation",len(val),"V3 MMR F1",historical["answer_f1"],flush=True)
    return m,train,val,prompts,baseline

def run(a):
    if a.action=="inspect":
        data,_=stage(a.root,a.bundle,a.data,DATA_MANIFEST,DATA_FILES)
        verify_dataset(data);return
    import numpy as np
    import torch,torch.distributed as dist
    from safetensors.torch import load_file
    rank=int(os.environ.get("LOCAL_RANK",0));world=int(os.environ.get("WORLD_SIZE",1))
    fail(torch.cuda.is_available() and world in (1,2) and torch.cuda.device_count()>=world,"Actual CUDA GPUs required")
    torch.cuda.set_device(rank);device=torch.device("cuda",rank)
    if world>1:dist.init_process_group("nccl",timeout=timedelta(minutes=30))
    torch.manual_seed(E.SEED);np.random.seed(E.SEED)
    m,train,val,prompts,baseline=verify_dataset(a.data)
    tok=tokenizer(a.data)
    fail(all(len(tok.encode(prompt_text(p["messages"]),add_special_tokens=False).ids)==p["prompt_tokens"]<=2048 for p in prompts),"Dev tokenizer parity failed")
    encoded=E.tokenize_data({"train":train[a.arm],"validation":val},prompts,tok)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    runtime={n:importlib.metadata.version(n) for n in ("torch","transformers","accelerate","bitsandbytes","peft","tokenizers")}
    signature=dict(version=4,arm=a.arm,dataset_sha=sha(a.data/DATA_MANIFEST),model=MODEL,revision=REV,
        precision="torch.float16",quantization="NF4 double quant",world_size=world,global_batch=E.GLOBAL_BATCH,
        rank=E.RANK,alpha=E.ALPHA,epochs=E.EPOCHS,lr=E.LR,seed=E.SEED,max_new=E.MAX_NEW,smoke=a.action=="smoke",
        runtime=runtime,gpu=torch.cuda.get_device_name(rank),implementation={n:sha(Path(__file__).with_name(n)) for n in ("train_scientific_reader_v4.py","scientific_reader_v4_engine.py","scientific_reader_v4_common.py")})
    path=out/"reader_checkpoint.pt"
    resume=path if path.exists() else Path(a.resume) if a.resume else None
    if a.action=="smoke":fail(not resume,"Use a fresh smoke output folder")
    if resume:
        ck=torch.load(resume,weights_only=True,map_location="cpu")
        fail(ck["meta"]["signature"]==signature,"Checkpoint incompatible: use same arm, data, code, runtime and GPU count")
        if a.action=="evaluate":fail(len(ck["meta"]["epochs"])==E.EPOCHS,"Complete both epochs first")
        del ck
    else:fail(a.action!="evaluate","Attach a completed training checkpoint")
    if rank==0:record(out/"runtime.json",signature)
    E.barrier()
    # Download once on rank 0; all ranks share snapshot.
    if rank==0:
        folder=E.prepare_snapshot(a.local_model,weights=True)
        record(out/"model_path.json",str(folder))
    E.barrier()
    folder=Path(load(out/"model_path.json"))
    fail(sha(folder/"tokenizer.json")==TOKENIZER_SHA,"Model tokenizer mismatch")
    cfg=load(folder/"config.json")
    fail((cfg["model_type"],cfg["hidden_size"],cfg["num_hidden_layers"])==("qwen3",2560,36),"Wrong model")
    model=E.load_reader(folder,rank,torch.float16)
    initial=load_file(str(a.data/"adapter_model.safetensors"),device="cpu")
    E.load_adapter(model,initial)
    args=SimpleNamespace(mode=a.action,epoch_limit=E.EPOCHS,save_every=25,max_minutes=a.max_minutes,resume=str(resume) if resume else None)
    if a.action=="evaluate":
        ck=torch.load(resume,weights_only=True,map_location="cpu");best,meta=ck["best"],ck["meta"];del ck
        if rank==0:
            E.record(out/"progress.json",meta);E.export_adapter(out,model,best)
    else:best,meta=E.train(args,model,encoded,signature,out,resume,rank,world,torch.float16,device)
    if a.action=="evaluate" or (a.action=="all" and len(meta["epochs"])==E.EPOCHS):
        E.evaluate(args,model,encoded,prompts,(a.data/"references.jsonl").read_bytes(),tok,best,meta,out,rank,world,device,initial,baseline)
    E.barrier()
    if dist.is_initialized():dist.destroy_process_group()

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["inspect","smoke","train","evaluate","all"])
    p.add_argument("--root",default="/kaggle/input");p.add_argument("--bundle");p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,default="control");p.add_argument("--resume");p.add_argument("--local-model");p.add_argument("--max-minutes",type=float,default=0)
    run(p.parse_args())

if __name__=="__main__":main()
