import sys, tempfile, unittest, json, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import scientific_reader_v71 as m

class V71Tests(unittest.TestCase):
    def test_selection_preserves_order_and_ties(self):
        self.assertEqual(m.selection(["a","b","c","d"],[0,4,4,9],2),["b","d"])
        self.assertEqual(m.selected_arms(["x","y"],[2,3]),{"order_top3":["x","y"],"focus_top3":["x","y"],"focus_top5":["x","y"]})
        self.assertEqual(m.selection([],[],3),[])
        with self.assertRaises(ValueError):m.selection(["x"],[float("nan")],3)
    def test_rank_masks_answer(self):
        self.assertEqual(m.rank_query("Which method?"),"Question: Which method?\nCandidate answer: [not supplied]")
    def test_fallback(self):
        for answer,limit,expected in [("Unanswerable",False,True),("",False,True),("Yes",True,True),("Yes",False,False)]:
            self.assertEqual(m.fallback({"answer":answer,"hit_token_limit":limit}),expected)
    def test_logical_reuse(self):
        a={"prompt_sha":"a","seconds":2,"prompt_tokens":10}
        b={"prompt_sha":"b","seconds":3,"prompt_tokens":20}
        self.assertEqual(m.logical_cost([a,b,a]),(2,5,30))
    def test_resume_excludes_diagnostic_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);out=p/"out";out.mkdir()
            plan=out/"plan.json";m.v5.record(plan,{"question_ids":["q"]})
            files={"plan.json":plan.read_bytes(),"retrieval/q.json":b"{}","diagnostic/q.json":b"oracle"}
            archive=p/"resume.zip"
            with zipfile.ZipFile(archive,"w") as z:
                for n,b in files.items():z.writestr(n,b)
                z.writestr("resume_manifest.json",json.dumps({"kind":"test","files":{n:m.v5.digest(b) for n,b in files.items()}}))
            m.safe_restore(archive,out,"test",("retrieval","diagnostic"),m.v5.sha(plan),("retrieval",))
            self.assertTrue((out/"retrieval/q.json").exists());self.assertFalse((out/"diagnostic").exists())
            (out/"retrieval/q.json").write_text("corruption")
            with self.assertRaises(ValueError):m.safe_restore(archive,out,"test",("retrieval","diagnostic"),m.v5.sha(plan),("retrieval",))
    def test_snapshot_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);out=p/"focused";out.mkdir()
            m.v5.record(out/"plan.json",{"question_ids":["q"]})
            m.v5.record(out/"rank/q.json",{"scores":[1]})
            m.snapshot(p)
            target=p/"restored";target.mkdir();(target/"plan.json").write_bytes((out/"plan.json").read_bytes())
            m.safe_restore(p/"scientific_reader_v71_resume.zip",target,"paperlens_v71_resume",m.STAGES,m.v5.sha(out/"plan.json"))
            self.assertEqual(m.v5.load(target/"rank/q.json"),{"scores":[1]})
if __name__=="__main__":unittest.main()
