import sys,pathlib,tempfile,unittest,zipfile,json
from unittest.mock import patch
from types import SimpleNamespace
HERE=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"scripts"))
import scientific_reader_v7 as v

class Tokenizer:
    def encode(self,text,add_special_tokens=False):
        return SimpleNamespace(ids=list(range(len(text.split()))))

def ref(texts,kind="extractive"):
    return {"kind":kind,"answer":"SECRET REFERENCE ANSWER","evidence":texts,"text":[x for x in texts if "FLOAT SELECTED" not in x]}

class Tests(unittest.TestCase):
    def test_oracle_is_complete_only_and_does_not_leak_answer(self):
        by={"p1":{"text":"One paragraph."},"p2":{"text":"Another paragraph."},"p3":{"text":"Irrelevant."}}
        rs=[ref(["One paragraph.","Another paragraph."]),ref(["Another paragraph."]),
            ref(["One paragraph.","unmatched"]),ref(["One paragraph.","FLOAT SELECTED: fig"])]
        result=v.oracle_ids(rs,by,"What is the method?",Tokenizer())
        self.assertEqual(result,{"ids":["p2"],"reason":"eligible"})
        msg=v.original_messages("What is the method?",by,result["ids"])
        self.assertNotIn("SECRET REFERENCE ANSWER",json.dumps(msg))
        self.assertNotIn("Irrelevant",json.dumps(msg))
        self.assertEqual(v.synthesis(msg)[1],msg[1])
        self.assertEqual(v.oracle_ids([ref(["unmatched"])],by,"Question?",Tokenizer())["reason"],"unmatched")
        self.assertEqual(v.oracle_ids([ref(["One paragraph.","FLOAT SELECTED: fig"])],by,"Question?",Tokenizer())["reason"],"no_complete_text_reference")
        with patch.object(v,"GOLD_CAP",1):
            self.assertEqual(v.oracle_ids([ref(["One paragraph."])],by,"Question?",Tokenizer())["reason"],"budget")

    def test_fixed_type_and_abstention(self):
        rows=[v.score_row("Unanswerable",[ref(["x"])],"a","p"),
              v.score_row("Yes",[{"kind":"none","answer":"Unanswerable","evidence":[],"text":[]}],"b","p"),
              v.score_row("Yes",[{"kind":"none","answer":"Unanswerable"},{"kind":"boolean","answer":"Yes"}],"c","q")]
        self.assertTrue(rows[0]["false_abstention"]);self.assertTrue(rows[1]["missed_abstention"])
        self.assertEqual(rows[2]["type"],"mixed");self.assertFalse(rows[2]["determinate"])
        s=v.aggregate(rows);self.assertEqual(s["determinate"],2);self.assertEqual(s["answerability_accuracy"],0)
        self.assertAlmostEqual(s["answer_f1"],100/3)

    def test_reuse_only_calibration_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            w=pathlib.Path(tmp);out=w/"dev";out.mkdir()
            q="a"*40;other="b"*40
            v.v5.record(w/"dev_questions.json",[{"id":"p","questions":[{"question_id":q}]}])
            runtime={"gpu_types":["T4"]};old={"mode":"dev","runtime":runtime,"question_ids":[q,other]}
            new={"runtime":runtime,"question_ids":[q]}
            v.v5.record(out/"plan.json",new)
            raw=json.dumps(old,sort_keys=True).encode();parent=v.v5.digest(raw)
            r={"question_id":q,"paper_id":"p","plan_sha":parent,"contexts":{
                "mmr":{"ids":["p1"],"prompt_sha":"x"},"expanded":{"ids":["p1"],"prompt_sha":"x"}}}
            rb=json.dumps(r).encode()
            b={"question_id":q,"paper_id":"p","plan_sha":parent,"retrieval_sha":v.v5.digest(rb),
               "base":{"answer":"Yes","prompt_sha":"x"},"expanded_attempt":None,"context_role":"mmr","context_ids":["p1"],"answer":"Yes"}
            src=w/"old.zip";members={"plan.json":raw,"retrieval/"+q+".json":rb,"reader/"+q+".json":json.dumps(b).encode(),
                                     "retrieval/"+other+".json":b"not used"}
            with zipfile.ZipFile(src,"w") as z:
                for n,data in members.items():z.writestr(n,data)
                z.writestr("resume_manifest.json",json.dumps({"kind":"paperlens_v5_resume","files":{n:v.v5.digest(b) for n,b in members.items()}}))
            with patch.object(v,"V6_PLAN_SHA",parent):v.import_v6(SimpleNamespace(work=w),src)
            self.assertEqual(v.progress(out),{"retrieval":1,"reader":1,"diagnostic":0})
            newr=out/"retrieval"/(q+".json");newb=out/"reader"/(q+".json")
            self.assertEqual(v.v5.load(newb)["retrieval_sha"],v.v5.sha(newr))
            self.assertEqual(v.v5.load(newr)["parent_record_sha"],v.v5.digest(rb))
            v.v5.record(out/"diagnostic"/(q+".json"),{"question_id":q})
            v.snapshot(w)
            dest=w/"other";v.v5.record(dest/"dev/plan.json",new)
            v.restore(dest,w/"scientific_reader_v7_resume.zip")
            self.assertEqual(v.progress(dest/"dev"),{"retrieval":1,"reader":1,"diagnostic":1})

    def test_reader_policy_rejects_missing_expansion(self):
        r={"contexts":{"mmr":{"ids":["a"],"prompt_sha":"x"},"expanded":{"ids":["a","b"],"prompt_sha":"y"}}}
        b={"base":{"answer":"Unanswerable","prompt_sha":"x"},"expanded_attempt":None,
           "answer":"Unanswerable","context_role":"mmr","context_ids":["a"]}
        with self.assertRaises(ValueError):v.reader_baseline(r,b)
        b["expanded_attempt"]={"answer":"Yes","hit_token_limit":False,"prompt_sha":"y"}
        b["answer"]="Yes";b["context_role"]="expanded";b["context_ids"]=["a","b"]
        self.assertEqual(v.reader_baseline(r,b)["answer"],"Yes")

if __name__=="__main__":unittest.main()
