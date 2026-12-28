"""Deterministic CPU tests; no GPU or model download."""
import json,sys,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import scientific_reader_v41 as V
from scientific_reader_v41_common import *

def prediction(answer,limit=False):
    return {"answer":answer,"hit_token_limit":limit}

def cache_row(q,base,expanded=None,review=None,margins=None):
    return dict(question_id=q,paper_id="p"+q,base=prediction(base),expanded=prediction(expanded) if expanded is not None else None,
                review=prediction(review) if review is not None else None,verification={n:{"margin":m} for n,m in (margins or {}).items()})

def ref(q,answer,kind="extractive"):
    return dict(question_id=q,paper_id="p"+q,references=[{"answer":answer,"type":kind}])

class V41(unittest.TestCase):
    def test_preserve_existing_answer(self):
        r=cache_row("1","correct","wrong","bad",{"expanded":50,"review":50})
        self.assertEqual(V.select_answer(r,{"kind":"verified","threshold":0})[0]["answer"],"correct")
    def test_verify_both_candidates_in_order(self):
        r=cache_row("1","Unanswerable","wrong","right",{"expanded":-1,"review":4})
        self.assertEqual(V.select_answer(r,{"kind":"verified","threshold":2})[1],"review")
        self.assertEqual(V.select_answer(r,{"kind":"verified","threshold":6})[1],"base")
        self.assertEqual(V.select_answer(r,{"kind":"expansion_only"})[0]["answer"],"wrong")
    def test_candidate_at_limit_is_rejected(self):
        r=cache_row("1","Unanswerable","wrong","right",{"expanded":50,"review":50})
        r["expanded"]["hit_token_limit"]=True
        self.assertEqual(V.select_answer(r,{"kind":"verified","threshold":0})[1],"review")
    def test_calibration_rejects_unsafe_threshold(self):
        rs={"1":cache_row("1","Unanswerable","right",margins={"expanded":5}),"2":cache_row("2","Unanswerable","guess",margins={"expanded":1})}
        refs=[ref("1","right"),ref("2","Unanswerable","none")]
        policy,detail=V.calibrate(rs,refs)
        self.assertEqual(policy,{"kind":"verified","threshold":4.0})
        self.assertEqual(detail["selected"]["missed_abstentions"],0)
        self.assertEqual(detail["selected"]["answer_f1"],100)
    def test_fallback_when_no_safe_gain(self):
        rs={"1":cache_row("1","Unanswerable","right",margins={"expanded":2}),"2":cache_row("2","Unanswerable","bad",margins={"expanded":3})}
        policy,_=V.calibrate(rs,[ref("1","right"),ref("2","Unanswerable","none")])
        self.assertEqual(policy,{"kind":"baseline"})
    def test_expansion_keeps_exact_base(self):
        paragraphs=[{"paragraph_id":"p1","text":"one two three"},{"paragraph_id":"p2","text":"extra evidence"},{"paragraph_id":"p3","text":"extra evidence"},{"paragraph_id":"p4","text":"too many "*10000}]
        msg=render([{"role":"system","content":"s"},{"role":"user","content":"Question: Q?"+SEP}],[paragraphs[0]])
        count=lambda m:len(prompt_text(m).split())
        row=dict(base_messages=msg,base_ids=["p1"],base_tokens=count(msg),mmr_paragraphs=paragraphs)
        result=V.expanded_context(row,count)
        self.assertEqual(result["ids"],["p1","p2"])
        self.assertLessEqual(result["prompt_tokens"],EXPAND_CAP)
    def test_resume_contains_complete_records_only(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out";p=out/"calibration";p.mkdir(parents=True)
            record(p/"plan.json",{"world":1})
            append_cache(p/"rank0.jsonl",{"question_id":"1","value":"done"})
            with (p/"rank0.jsonl").open("ab") as f:f.write(b'{"question_id":')
            V.snapshot(out)
            target=Path(d)/"new";V.restore(target,out/V.RESUME_NAME)
            self.assertEqual(set(read_cache(target/"calibration"/"rank0.jsonl")),{"1"})
    def test_paired_answerability(self):
        refs=[ref("1","correct"),ref("2","Unanswerable","none")]
        a={"1":prediction("Unanswerable"),"2":prediction("Unanswerable")}
        b={"1":prediction("correct"),"2":prediction("Unanswerable")}
        _,x=score(a,refs);_,y=score(b,refs)
        self.assertEqual(V.paired_answerability(x,y)["delta_pp"],50.0)
    def test_paper_bootstrap_score(self):
        refs=[ref("1","correct"),ref("2","Unanswerable","none")]
        a={"1":prediction("Unanswerable"),"2":prediction("Unanswerable")}
        b={"1":prediction("correct"),"2":prediction("Unanswerable")}
        _,x=score(a,refs);_,y=score(b,refs)
        self.assertEqual(paired(x,y)["delta_pp"],50.0)
    def test_smoke_unpaired_input_rejected(self):
        with self.assertRaises(ValueError):V.calibrate({"1":cache_row("1","correct")},[ref("2","right")])
if __name__=="__main__":unittest.main()
