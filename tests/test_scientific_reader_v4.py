import unittest,sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import scientific_reader_v4_common as C
import scientific_reader_v4_engine as E

class TestV4(unittest.TestCase):
    def test_support_filter(self):
        l=dict(question_id="q",paper_id="p",question="Q?",answer="A",answer_type="extractive",gold_ids=["g","g2"])
        ctx=dict(paragraphs=[{"paragraph_id":"g","text":"A"}],messages=[{"role":"system","content":"s"},{"role":"user","content":"Question: Q?\n\nEvidence:\n[1] A"}])
        row,status=C.build_training_row(l,ctx,"mmr_budget")
        self.assertIsNone(row);self.assertEqual(status,"incomplete_support")
        ctx["paragraphs"].append({"paragraph_id":"g2","text":"B"})
        row,status=C.build_training_row(l,ctx,"mmr_budget")
        self.assertEqual(row["answer"],"A")
        self.assertEqual(status,"accepted")
        l.update(answer_type="none",gold_ids=[],answer="Unanswerable")
        self.assertEqual(C.build_training_row(l,ctx,"mmr_budget")[0]["answer"],"Unanswerable")
    def test_balance_size_and_provenance(self):
        rs=[dict(example_id=str(i),answer_type=t,answer=t) for i,t in enumerate(["extractive","extractive","abstractive","boolean","none"]*8)]
        out=C.balance_train(rs)
        self.assertEqual(len(rs),len(out));self.assertEqual(len(C.index(out,"example_id")),len(out))
        self.assertEqual(C.Counter(x["answer_type"] for x in out),dict(extractive=18,abstractive=10,boolean=6,none=6))
    def test_torn_cache(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"cache.jsonl"
            C.append_cache(p,dict(question_id="q",scores={}))
            with p.open("ab") as f:f.write(b'{"question_id"')
            self.assertEqual(set(C.read_cache(p,repair=True)),{"q"})
            C.append_cache(p,dict(question_id="r",scores={}))
            self.assertEqual(set(C.read_cache(p)),{"q","r"})
    def test_archive_stage_nested(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root);f=p/"x";f.mkdir();(f/"data").write_text("x")
            C.record(f/"manifest.json",dict(files={"data":dict(size=1,sha256=C.sha(f/"data"))}))
            C.atomic_zip(p/"unrelated-name.zip",f,["data","manifest.json"])
            target,m=C.stage(p,p/"unrelated-name.zip",p/"staged","manifest.json",{"data"})
            self.assertEqual((target/"data").read_text(),"x")
    def test_policy_is_label_free(self):
        self.assertEqual(C.assigned_policy("q","validation"),"mmr_budget")
        self.assertEqual(C.assigned_policy("q","train"),C.assigned_policy("q","train"))
    def test_scoring_paired(self):
        ref=[dict(question_id="q",paper_id="p",references=[dict(type="extractive",answer="answer")])]
        a,aa=E.score({"q":dict(answer="wrong",hit_token_limit=False)},ref)
        b,bb=E.score({"q":dict(answer="answer",hit_token_limit=False)},ref)
        self.assertEqual(E.paired(aa,bb)["delta_pp"],100)
if __name__=="__main__":unittest.main()
