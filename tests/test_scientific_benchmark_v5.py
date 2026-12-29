import importlib.util
import json
import pathlib
import tempfile
import unittest
import zipfile
import sys

script=pathlib.Path(__file__).resolve().parents[1]/'scripts/scientific_benchmark_v5.py'
spec=importlib.util.spec_from_file_location('v5',script)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)

class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):
        return type('Encoded',(),{'ids':list(range(len(text.split())))})()

class Tests(unittest.TestCase):
    def test_roundtrip_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=pathlib.Path(tmp);a=t/'a';b=t/'b';q='a'*40
            plan={'question_ids':[q]}
            v.record(a/'plan.json',plan);v.record(b/'plan.json',plan)
            v.record(a/'retrieval'/f'{q}.json',{'question_id':q,'plan_sha':v.sha(a/'plan.json')})
            z=t/'resume.zip';v.snapshot(a,z);v.restore(b,z)
            self.assertEqual(v.sha(a/'retrieval'/f'{q}.json'),v.sha(b/'retrieval'/f'{q}.json'))
            v.validate_inventory(b,'retrieval')
            with zipfile.ZipFile(z) as archive:archive.extractall(t/'expanded')
            v.restore(b,t/'expanded')
            v.record(b/'plan.json',{'question_ids':['b'*40]})
            with self.assertRaises(ValueError):v.restore(b,z)

    def test_chunk_and_context(self):
        q={'question_id':'a'*40,'paper_id':'p','question':'How many models?'}
        paper={'id':'p','title':'Paper','abstract':'An abstract.',
               'full_text':[{'section_name':'Results','paragraphs':[' '.join('token'+str(i) for i in range(450)), 'A result \n with spaces.']}],
               'questions':[q]}
        chunks=v.source_chunks(paper)
        self.assertEqual(len(chunks),5)
        self.assertEqual(chunks[-1]['text'],'A result with spaces.')
        self.assertEqual(chunks[-1]['original_paragraph'],'A result \n with spaces.')
        top=[x['chunk_id'] for x in chunks]
        scores={x:float(i) for i,x in enumerate(top)}
        ctx=v.build_contexts({**q,'chunks':chunks,'orders':{'dense':top}},scores,FakeTokenizer())
        self.assertEqual(ctx['expanded']['ids'][:len(ctx['mmr']['ids'])],ctx['mmr']['ids'])
        self.assertEqual(len(ctx['mmr']['ids']),3)
        self.assertIn('quantity',v.system_messages(q['question'])[0]['content'])
        self.assertIn('yes/no',v.question_hint('Does the system work?'))
        self.assertTrue(v.valid_candidate({'answer':'Yes','hit_token_limit':False}))
        self.assertFalse(v.valid_candidate({'answer':'Unanswerable','hit_token_limit':False}))
        self.assertFalse(v.valid_candidate({'answer':'Yes','hit_token_limit':True}))

    def test_audit_sanitization(self):
        qid='a'*40
        papers={'p':{'title':'Title','abstract':'Abstract','full_text':[],
                     'qas':[{'question_id':qid,'question':'Question?','answers':[{'answer':'secret'}]}]}}
        result=v.sanitized_papers(papers)
        self.assertEqual(result[0]['questions'],[{'question_id':qid,'paper_id':'p','question':'Question?'}])
        self.assertNotIn('secret',json.dumps(result));self.assertNotIn('answers',json.dumps(result))
        papers['p']['qas']*=2
        with self.assertRaises(ValueError):v.question_inventory(papers)


    def test_prediction_assembly(self):
        with tempfile.TemporaryDirectory() as temp:
            w=pathlib.Path(temp);o=w/'test';qid='a'*40
            q=dict(question_id=qid,paper_id='p',question='Does it work?')
            paper=dict(id='p',title='Paper',abstract='An abstract.',full_text=[
                dict(section_name='Results',paragraphs=['A result.'])],questions=[q])
            v.record(w/'test_questions.json',[paper])
            v.record(o/'plan.json',dict(mode='test',manifest_sha=v.INPUT_SHA,
                implementation_sha=v.sha(script),questions_sha=v.sha(w/'test_questions.json'),question_ids=[qid]))
            plan_sha=v.sha(o/'plan.json')
            ids=list(dict.fromkeys(x['paragraph_id'] for x in v.paper_chunks(paper)))
            ctx={'dense':dict(ids=ids[:1],tokens=10,prompt_sha='dense'),
                 'mmr':dict(ids=ids[:1],tokens=11,prompt_sha='mmr'),
                 'expanded':dict(ids=ids,tokens=18,prompt_sha='expanded')}
            rp=o/'retrieval'/f'{qid}.json'
            v.record(rp,dict(plan_sha=plan_sha,question_id=qid,paper_id='p',contexts=ctx,dense_seconds=.2,rerank_seconds=1))
            def pred(context, answer, limit=False):
                return dict(answer=answer,prompt_sha=context,prompt_tokens=ctx[context]['tokens'],
                            seconds=.1,hit_token_limit=limit)
            base=pred('mmr','Unanswerable')
            expanded=pred('expanded','Yes')
            data=dict(plan_sha=plan_sha,question_id=qid,paper_id='p',retrieval_sha=v.sha(rp),
                      predictions=dict(frozen_dense=pred('dense','No'),tuned_dense=pred('dense','Unanswerable'),
                      tuned_mmr=base,adaptive=expanded),expanded_attempt=expanded,adaptive_context='expanded')
            path=o/'reader'/f'{qid}.json'
            v.record(path,data)
            preds,diag,decisions=v.create_predictions(w,o)
            self.assertEqual(preds['adaptive'][qid]['answer'],'Yes')
            self.assertEqual(preds['adaptive'][qid]['evidence'],['An abstract.','A result.'])
            self.assertEqual(preds['tuned_mmr'][qid]['evidence'],[])
            self.assertEqual(decisions,{'attempted':1,'accepted':1})
            self.assertAlmostEqual(diag['adaptive'][qid]['generation_seconds'],.2)
            data['expanded_attempt']['hit_token_limit']=True
            v.record(path,data)
            with self.assertRaises(ValueError):v.create_predictions(w,o)

    def test_paper_paired_bootstrap(self):
        rows=[{'paper_id':'p','question_id':'a','answer_f1':0.2},{'paper_id':'p','question_id':'b','answer_f1':0.6}]
        changed=[{**x,'answer_f1':x['answer_f1']+.1} for x in rows]
        r=v.paired(rows,changed)
        self.assertAlmostEqual(r['delta_pp'],10)
        self.assertAlmostEqual(r['low_pp'],10)

if __name__=='__main__':unittest.main()
