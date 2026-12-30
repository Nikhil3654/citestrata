import sys, unittest, json, pathlib
HERE=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"scripts"))
import scientific_evidence_v6 as v

def annotation(answer="A", evidence=("A paragraph.",), unanswerable=False):
    return {"answer":{"unanswerable":unanswerable,"extractive_spans":[] if unanswerable else [answer],
                       "free_form_answer":"","yes_no":None,"evidence":list(evidence)}}

class Tests(unittest.TestCase):
    def test_split_is_paper_disjoint_and_deterministic(self):
        papers={str(i):{} for i in range(281)}
        a,b=v.split_dev(papers)
        self.assertEqual((len(a),len(b)),(141,140))
        self.assertFalse(a&b);self.assertEqual(a|b,set(papers))
        self.assertEqual((a,b),v.split_dev(dict(reversed(list(papers.items())))))

    def test_reference_format(self):
        q={"answers":[annotation(evidence=("Text","FLOAT SELECTED: x")),annotation(unanswerable=True)]}
        a,b=v.refs(q)
        self.assertEqual(a["text"],["Text"])
        self.assertEqual(a["evidence"],["Text","FLOAT SELECTED: x"])
        self.assertEqual(b["answer"],"Unanswerable");self.assertEqual(b["text"],[])

    def test_training_excludes_alternative_reference_positives(self):
        p={"title":"Title","abstract":"Different abstract","full_text":[{"section_name":"Results",
            "paragraphs":["First evidence.","Second evidence.","Negative text."]}],
           "qas":[{"question_id":"a"*40,"question":"What result?",
              "answers":[annotation("first",("First evidence.",)),annotation("second",("Second evidence.",))]}]}
        rows,counts=v.build_training({"p":p})
        self.assertEqual(counts["positive"],2)
        self.assertTrue(all(r["paragraph"] not in ("First evidence.","Second evidence.") for r in rows if r["label"]==0))
        self.assertEqual(rows,v.build_training({"p":p})[0])

    def test_policies_and_answer_invariance(self):
        row=dict(question_id="q",paper_id="p",question="What?",answer="Model",candidates=[
                 {"text":"Model evidence"},{"text":"Noise"},{"text":"Other"}],
                 question_only=[0,2,1],answer_aware=[5,0,1])
        self.assertEqual(v.select(row,"answer_aware",("top",1)),["Model evidence"])
        self.assertEqual(v.select(row,"learned_question_only",("top",1)),["Noise"])
        self.assertEqual(v.select(row,"answer_aware",("margin",.5)),["Model evidence"])
        self.assertEqual(v.select({**row,"candidates":[],"answer_aware":[]},"answer_aware",("top",1)),[])
        refs=[dict(answer="Model",evidence=["Model evidence"],text=["Model evidence"])]
        base=v.measures(row,v.select(row,"context_all"),refs)
        trained=v.measures(row,v.select(row,"answer_aware",("top",1)),refs)
        self.assertEqual(base["answer_f1"],trained["answer_f1"])
        self.assertGreater(trained["evidence_f1"],base["evidence_f1"])
        policy,scores=v.choose([row],{"q":refs},"answer_aware")
        self.assertEqual(policy,["top",1])
        self.assertEqual(v.evidence_f1([],[]),1.)
        self.assertEqual(v.evidence_f1(["x"],[]),0.)

if __name__=="__main__":unittest.main()
