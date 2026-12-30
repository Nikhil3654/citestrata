"""Compare completed V4 arms directly on the identical development questions."""
import argparse,json,zipfile
from pathlib import Path
from scientific_reader_v4_common import fail
from scientific_reader_v4_engine import paired,norm

def read(path):
    with zipfile.ZipFile(path) as z:
        return [json.loads(z.read(n)) for n in ("summary.json","scores.json","predictions.json")]
def compare(control,retrieval):
    c,cs,cp=read(control);r,rs,rp=read(retrieval)
    fail(c["config"]["arm"]=="control" and r["config"]["arm"]=="retrieval","Expected control then retrieval")
    fail({k:v for k,v in c["config"].items() if k!="arm"}=={k:v for k,v in r["config"].items() if k!="arm"},"Training configurations differ")
    fail(c["baseline_parity"]["passed"] and r["baseline_parity"]["passed"],"A fresh baseline failed parity")
    fail(set(cp["frozen"])==set(rp["frozen"]) and len(cp["frozen"])==253,"Different dev IDs")
    agreement=sum(norm(cp["frozen"][q]["answer"])==norm(rp["frozen"][q]["answer"]) for q in cp["frozen"])/253
    fail(agreement>=.95,"Fresh baselines disagree")
    return dict(control=c["tuned"],retrieval=r["tuned"],retrieval_minus_control=paired(cs["tuned"],rs["tuned"]),
                control_minus_initial=c["paired_answer_f1"],retrieval_minus_initial=r["paired_answer_f1"],
                fresh_baseline_agreement=agreement,selected_epochs={"control":c["selected_epoch"],"retrieval":r["selected_epoch"]},
                scope="Internal development only. Report the paired interval; no held-out claim.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("control");p.add_argument("retrieval");p.add_argument("--output",type=Path)
    a=p.parse_args();result=compare(a.control,a.retrieval);raw=json.dumps(result,indent=2)+"\n"
    if a.output:a.output.write_text(raw)
    print(raw)
