import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import scientific_reader_v72 as m

def row(i=0,paper="paper"):
    return dict(paper_id=paper,question_id=f"q{i}",question="What value was reported?",
        paragraphs=[dict(id="p1",text="The sample contains 20 examples."),dict(id="p2",text="Results from another dataset.")],
        candidates=dict(adaptive_base=dict(answer="Unanswerable",clipped=False,ids=["p1","p2"],prompt_tokens=20),
            focus_top3=dict(answer="20 examples",clipped=False,ids=["p1"],prompt_tokens=10),
            focus_top5=dict(answer="20 examples",clipped=False,ids=["p1","p2"],prompt_tokens=16)))

class Tests(unittest.TestCase):
    def test_features_without_reference_labels(self):
        q=row();f=m.feature_rows(q,[.2,.3],{"adaptive_base":None,"focus_top3":[2.,-1.],"focus_top5":[2.,-1.]})
        self.assertEqual(set(f["focus_top3"]),set(m.FEATURES))
        self.assertEqual(f["adaptive_base"]["support_max"],0.)
        self.assertEqual(f["focus_top3"]["support_max"],2.)
        self.assertEqual(f["focus_top3"]["numeric_coverage"],1.)
        self.assertEqual(f["focus_top3"]["literal_span"],1.)
        q["labels"]={k:0. for k in m.ARMS}
        self.assertEqual(f,m.feature_rows(q,[.2,.3],{"adaptive_base":None,"focus_top3":[2.,-1.],"focus_top5":[2.,-1.]}))
    def test_selection_margin_and_invalid(self):
        q=row();self.assertEqual(m.choose(q,dict(zip(m.ARMS,[0.,.02,.01]))),m.ARMS[0])
        self.assertEqual(m.choose(q,dict(zip(m.ARMS,[0.,.5,.5]))),m.ARMS[1])
        q["candidates"][m.ARMS[1]]["clipped"]=True
        self.assertEqual(m.choose(q,dict(zip(m.ARMS,[0.,.5,.4]))),m.ARMS[2])
        q["candidates"][m.ARMS[2]]["answer"]=""
        self.assertEqual(m.choose(q,dict(zip(m.ARMS,[0.,.5,.4]))),m.ARMS[0])
        q["candidates"][m.ARMS[2]]["answer"]="Unanswerable"
        self.assertEqual(m.choose(q,dict(zip(m.ARMS,[0.,.5,.4]))),m.ARMS[2])
    def test_agreement(self):
        q=row();self.assertEqual(m.agreement(q),m.ARMS[1])
        q["candidates"][m.ARMS[2]]["answer"]="No"
        self.assertEqual(m.agreement(q),m.ARMS[0])
    def data(self):
        qs=[]
        for i in range(15):
            q=row(i,f"paper{i//2}")
            q["features"]=m.feature_rows(q,[.2,.3],{"adaptive_base":None,"focus_top3":[2.,-1.],"focus_top5":[2.,-1.]})
            q["labels"]={m.ARMS[0]:0.,m.ARMS[1]:1.,m.ARMS[2]:.9}
            qs.append(q)
        return qs
    def test_grouped_crossfit_and_fit(self):
        qs=self.data();fold=m.folds_for(qs)
        before,audit=m.crossfit(qs,m.FEATURES,fold)
        self.assertEqual(len(before),len(qs))
        self.assertTrue(all(a["overlap_papers"]==0 for a in audit))
        self.assertEqual(sum(a["validation_questions"] for a in audit),len(qs))
        self.assertTrue(all(v["arm"]!=m.ARMS[0] for v in before.values()))
        # Change labels ONLY on holdout papers; their own fold predictions must be unchanged.
        other=copy.deepcopy(qs)
        for q in other:
            if fold[q["paper_id"]]==0:q["labels"]={k:1-v for k,v in q["labels"].items()}
        after,_=m.crossfit(other,m.FEATURES,fold)
        for q in qs:
            if fold[q["paper_id"]]==0:self.assertEqual(before[q["question_id"]],after[q["question_id"]])
        model=json.loads(json.dumps(m.fit_ranker(qs,m.FEATURES)))
        self.assertEqual(set(m.predict(model,qs[0])),set(m.ARMS))
    def test_score_export_smoke(self):
        with tempfile.TemporaryDirectory() as t:
            work=Path(t);out=work/"verification"
            qs=self.data()
            for q in qs:q.pop("features");q.pop("labels")
            refs={q["question_id"]:[dict(kind="extractive",answer="20 examples")] for q in qs}
            plan={"question_ids":[q["question_id"] for q in qs],"selector":{"model.safetensors":"mock"}}
            m.v5.record(out/"plan.json",plan)
            m.v5.record(work/"candidates.json",qs)
            m.v5.record(work/"dev_references.json",refs)
            m.v5.record(work/"split_audit_v7.json",{"official_test_loaded":False})
            ps=m.v5.sha(out/"plan.json")
            for q in qs:
                vals={"adaptive_base":None,"focus_top3":[2.,-1.],"focus_top5":[2.,-1.]}
                m.v5.record(out/"features"/(q["question_id"]+".json"),dict(plan_sha=ps,question_id=q["question_id"],paper_id=q["paper_id"],candidate_sha=m.canonical(q),features=m.feature_rows(q,[.2,.3],vals),query_logits=[.2,.3],answer_logits=vals,seconds=.1,pairs=4))
            score_sha=m.canonical(sorted((k,q["paper_id"],q["question_id"],m.v7.score_row(q["candidates"][k]["answer"],refs[q["question_id"]],q["question_id"],q["paper_id"])["answer_f1"]) for q in qs for k in m.ARMS))
            with patch.object(m,"load_plan",return_value=(plan,ps)),patch.object(m,"PRED_SHA",m.pred_digest(qs)),patch.object(m,"SCORE_SHA",score_sha),patch("builtins.print"):
                m.score(SimpleNamespace(work=work))
            z=zipfile.ZipFile(work/"scientific_reader_v72_results.zip")
            self.assertIsNone(z.testzip())
            summary=json.loads(z.read("summary.json"))
            self.assertEqual(summary["reader_generation_calls"],0)
            self.assertEqual(summary["metrics"]["oof_full"]["questions"],len(qs))
            self.assertEqual(summary["metrics"]["oracle"]["answer_f1"],100.)
            self.assertEqual(json.loads(z.read("candidate_rankers.json"))["status"],"calibration_fit_unconfirmed")

    def test_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            work=Path(t);out=work/"verification";m.v5.record(out/"plan.json",{"question_ids":["q1"]})
            m.v5.record(out/"features/q1.json",{"question_id":"q1"})
            m.snapshot(work);archive=work/"scientific_reader_v72_resume.zip"
            dest=work/"other";m.v5.record(dest/"plan.json",{"question_ids":["q1"]})
            m.v71.safe_restore(archive,dest,"paperlens_v72_resume",("features",),m.v5.sha(dest/"plan.json"))
            self.assertEqual(m.v5.load(dest/"features/q1.json"),{"question_id":"q1"})
            m.v5.record(dest/"features/q1.json",{"question_id":"tampered"})
            with self.assertRaises(ValueError):m.v71.safe_restore(archive,dest,"paperlens_v72_resume",("features",),m.v5.sha(dest/"plan.json"))

if __name__=="__main__":unittest.main()
