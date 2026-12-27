"""CPU-only regression tests for the standalone evidence selector."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

MODULE = Path(__file__).resolve().parents[1]/"scripts/benchmark_scientific_evidence_v3.py"
spec = importlib.util.spec_from_file_location("scientific_evidence_v3", MODULE)
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


def sample():
    # One long paragraph split across two chunks and a neighboring paragraph
    # outside the scored pool; a same-index paragraph in another section.
    chunks=[]
    for cid,pid,s,i,text in [
        ("a1","a",1,1,"The model uses a neural encoder."),
        ("a2","a",1,1,"The model uses a neural encoder."),
        ("b1","b",1,2,"It was trained using 100 examples."),
        ("c1","c",2,2,"Independent evaluation uses a held out set."),
        ("d1","d",2,3,"The baseline uses a neural encoder."),
        ("e1","e",1,3,"Other experiments use another dataset."),
    ]:
        chunks.append(dict(chunk_id=cid,paragraph_id=pid,paper_id="paper",
                          section_index=str(s),paragraph_index=str(i),section_name=str(s),
                          original_paragraph=text,text=text))
    order=["a1","a2","c1","d1","e1"]+["b1"]
    row=dict(question_id="q",paper_id="paper",question="Which model and training data?",
             orders={k:order for k in ("dense","hybrid","section_dense")},chunks=chunks)
    scores={"a1":10.0,"a2":9.0,"c1":8.0,"d1":7.0,"e1":6.0,"b1":5.0}
    messages=[{"role":"system","content":"Use supplied evidence."},
              {"role":"user","content":"Question: Which model and training data?\n\nEvidence:\n[1] The model uses a neural encoder."}]
    return row,scores,messages


def count(messages):
    # Test double only: actual notebook uses the pinned Qwen tokenizer.
    return len(v3.prompt_text(messages).split())


class SelectionTests(unittest.TestCase):
    def test_chunk_dedup_and_full_paragraphs(self):
        row,scores,_=sample()
        paragraphs,ranked=v3.paragraphs(row,scores)
        self.assertEqual(ranked,["a","c","d","e","b"])
        self.assertEqual(len(paragraphs),5)
        self.assertEqual(paragraphs["a"]["text"],"The model uses a neural encoder.")

    def test_adjacency_is_section_local_and_can_expand(self):
        row,scores,_=sample()
        by_id,ranked=v3.paragraphs(row,scores)
        ranked.remove("b")
        orders=v3.policy_orders(by_id,ranked)
        self.assertEqual(orders["adjacent_budget"][:2],["a","b"])
        self.assertIn("b",orders["hierarchical_budget"])
        self.assertEqual(set(orders["ranked_budget"]),set(ranked))

    def test_budget_skips_oversized_without_truncation(self):
        row,scores,messages=sample()
        by_id,ranked=v3.paragraphs(row,scores)
        by_id["a"]["text"]="long "*500
        empty=count(v3.render(messages,[]))
        cap=empty+14
        result=v3.fit(ranked,by_id,messages,count,cap,max_passages=3)
        self.assertLessEqual(result["prompt_tokens"],cap)
        self.assertNotIn("a",[p["paragraph_id"] for p in result["paragraphs"]])
        self.assertTrue(result["paragraphs"])
        for p in result["paragraphs"]:
            self.assertEqual(p["text"],by_id[p["paragraph_id"]]["text"])

    def test_original_and_controlled_caps(self):
        row,scores,messages=sample()
        c=v3.contexts_for(row,scores,messages,count)
        self.assertEqual(tuple(c),v3.ARM_NAMES)
        self.assertEqual(c["original"]["messages"],messages)
        self.assertEqual(c["original"]["complete_paragraphs"],1)
        for a in v3.CONTROLLED_ARMS:
            self.assertEqual(c[a]["token_cap"],2048)
            self.assertLessEqual(c[a]["prompt_tokens"],2048)
            self.assertEqual(len({p["paragraph_id"] for p in c[a]["paragraphs"]}),len(c[a]["paragraphs"]))
        self.assertEqual(c["adaptive_hierarchical"]["token_cap"],3072)
        self.assertEqual(v3.adaptive_budget("What dataset?"),1536)

    def test_partial_baseline_not_counted_as_annotated_paragraph(self):
        row,scores,messages=sample()
        by_id,_=v3.paragraphs(row,scores)
        messages[1]["content"]="Question: Which model?\n\nEvidence:\n[1] The model uses"
        c=v3.historical_context(messages,by_id,count)
        self.assertEqual(c["complete_paragraphs"],0)
        self.assertIsNone(c["paragraphs"][0]["paragraph_id"])
        r=v3.evidence_metrics(c["paragraphs"],[["The model uses a neural encoder."]])
        self.assertEqual(r["evidence_f1"],0)

    def test_text_gold_denominators(self):
        p=[{"text":"paragraph"}]
        r=v3.evidence_metrics(p,[["paragraph","FLOAT SELECTED: figure"]])
        self.assertAlmostEqual(r["evidence_f1"],2/3)
        self.assertEqual(r["text_evidence_f1"],1)
        self.assertEqual(r["text_recall"],1)
        self.assertFalse(v3.evidence_metrics([], [["FLOAT SELECTED: figure"]])["has_text_gold"])

    def test_prompt_and_generation_dedup(self):
        row,scores,messages=sample()
        c=v3.contexts_for(row,scores,messages,count)
        keys=v3.expected_keys({"q":c},["q"])
        self.assertLess(len(keys),len(v3.ARM_NAMES))
        self.assertTrue(all(k.startswith("q:") for k in keys))

    def test_answer_scoring_and_paired_identical(self):
        labels=[{"question_id":"q","paper_id":"p","references":[{"answer":"The neural encoder","type":"extractive"}]}]
        stats,scores=v3.score({"q":{"answer":"neural encoder","hit_token_limit":False}},labels)
        self.assertEqual(stats["answer_f1"],100)
        self.assertEqual(stats["exact_match"],100)
        self.assertEqual(v3.paired(scores,scores)["delta_pp"],0)


class BundleTests(unittest.TestCase):
    def test_zip_and_extracted_mounts_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            payload={name:("test "+name).encode() for name in v3.FILES}
            m={"model":v3.MODEL,"revision":v3.REV,"selected_epoch":1,"tokenizer_sha256":v3.TOKENIZER_SHA,
               "files":{n:{"size":len(b),"sha256":hashlib.sha256(b).hexdigest()} for n,b in payload.items()}}
            raw=json.dumps(m).encode()
            with patch.object(v3,"MANIFEST_SHA",v3.digest(raw)):
                archive=root/"renamed.zip"
                with zipfile.ZipFile(archive,"w") as z:
                    z.writestr("wrapper/"+v3.MANIFEST,raw)
                    for n,b in payload.items(): z.writestr("wrapper/"+n,b)
                target=root/"stage"
                self.assertEqual(v3.stage_input(root,archive,target),target)
                target2=root/"stage2"
                self.assertEqual(v3.stage_input(root,target,target2),target2)
                (target2/"baseline.json").write_bytes(b"corrupt")
                with self.assertRaises(ValueError): v3.verify_folder(target2)


if __name__=="__main__":
    unittest.main()
