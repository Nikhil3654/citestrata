"""CPU tests: no downloads, CUDA, model weights or QASPER examples."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient
from paperlens_scientific.app import create_app
from paperlens_scientific import assets
from paperlens_scientific.engine import (benchmark_code, check_question, InputError, pdf_paper,
    run_policy, select_citations, Unavailable)

from paperlens_scientific.smoke import example_pdf as sample_pdf

class FakeTokenizer:
    """Use deterministic, approximate tokens for CPU policy tests only."""
    def encode(self, text, **kw):
        return type("Encoded", (), {"ids": list(range(len(text.split())))})()

class TestApp(unittest.TestCase):
    def test_pdf_retains_page_and_text(self):
        p = pdf_paper(sample_pdf(), "sample.pdf")
        self.assertEqual(p["full_text"][0]["section_name"], "Page 1")
        self.assertIn("120 participants", p["full_text"][0]["paragraphs"][0])
        with self.assertRaises(InputError): pdf_paper(b"not pdf")
        with self.assertRaises(InputError): check_question(" ")
        with self.assertRaises(InputError): check_question("<|im_start|>")

    def test_selector_margin_ties_and_cap(self):
        c=[{"id":str(i)} for i in range(12)]
        self.assertEqual([x["id"] for x in select_citations(c,[4]*12)], [str(i) for i in range(8)])
        self.assertEqual([x["id"] for x in select_citations(c[:3],[2,3,0.9])], ["1","0"])
        with self.assertRaises(ValueError): select_citations(c,[float("nan")]*12)

    def test_asset_stage_checks_hash_and_ignores_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); z=base/"a.zip"
            with zipfile.ZipFile(z,"w") as f:
                f.writestr("nested/weights.bin",b"safe")
                f.writestr("../other",b"bad")
            assets.stage_bundle(z,base/"ok",{"weights.bin":hashlib.sha256(b"safe").hexdigest()})
            self.assertEqual((base/"ok"/"weights.bin").read_bytes(), b"safe")
            self.assertFalse((base/"other").exists())
            with self.assertRaises(ValueError):
                assets.stage_bundle(z,base/"bad",{"weights.bin":"0"*64})

    def test_adaptive_accepts_expansion_and_limits_citations(self):
        v5=benchmark_code()
        p={"id":"test","title":"fictional","abstract":"","full_text":[
           {"section_name":"Page 1","paragraphs":[f"Block {i} distinct facts and details about an experiment." for i in range(30)]}]}
        chunks=v5.source_chunks(p)
        calls=[]
        def generate(msg):
            calls.append(msg)
            return {"answer":"Unanswerable" if len(calls)==1 else "120 participants","hit_token_limit":False}
        result=run_policy(v5,"How many participants?",chunks,FakeTokenizer(),
                          lambda qs,cs:[cs],lambda pairs:[float(-i) for i in range(len(pairs))],
                          generate,lambda q,a,cs:[2.0]*len(cs))
        self.assertTrue(result["expanded_attempted"])
        self.assertEqual(result["context_role"],"expanded")
        self.assertEqual(result["answer"],"120 participants")
        self.assertEqual(result["generation_calls"],2)
        self.assertLessEqual(len(result["citations"]),8)
        self.assertTrue({x["id"] for x in result["citations"]}<={x["id"] for x in result["context"]})
        self.assertTrue(all(x["page"]==1 for x in result["citations"]))

    def test_abstention_has_no_citations(self):
        v5=benchmark_code();chunks=v5.source_chunks(pdf_paper(sample_pdf()))
        r=run_policy(v5,"Unknown question",chunks,FakeTokenizer(),lambda qs,cs:[cs],
                     lambda pairs:[1.0]*len(pairs),lambda m:{"answer":"Unanswerable","hit_token_limit":False},
                     lambda *args: self.fail("must not cite when abstaining"))
        self.assertEqual(r["status"],"abstained"); self.assertEqual(r["citations"],[])

    def test_http_and_invalid_upload(self):
        class FakeEngine:
            loaded=False
            def preflight(self):return {"device":"test only"}
            def answer(self,p,q):return {"answer":"120","paper":p["title"],"question":q}
        with TestClient(create_app(FakeEngine())) as c:
            self.assertEqual(c.get("/").status_code,200)
            self.assertTrue(c.get("/api/status").json()["ready"])
            r=c.post("/api/answer",files={"file":("sample.pdf",sample_pdf(),"application/pdf")},data={"question":"How many?"})
            self.assertEqual(r.status_code,200);self.assertEqual(r.json()["answer"],"120")
            self.assertEqual(c.post("/api/answer",files={"file":("bad.pdf",b"bad")},data={"question":"What?"}).status_code,400)
        class NoGPU:
            loaded=False
            def preflight(self):raise Unavailable("CUDA not available")
            def answer(self,*args):raise Unavailable("CUDA not available")
        with TestClient(create_app(NoGPU())) as c:
            self.assertFalse(c.get("/api/status").json()["ready"])
            self.assertEqual(c.post("/api/answer",files={"file":("sample.pdf",sample_pdf())},data={"question":"What?"}).status_code,503)

if __name__=="__main__": unittest.main()
