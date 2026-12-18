"""Runnable checks for evidence boundaries, durable memory and safe disable."""
import json
from pathlib import Path
import tempfile
import unittest
from engine import Engine, FIELDS, config, validate_extraction

class Checks(unittest.TestCase):
    def test_synthesis_evidence_boundary(self):
        from unittest.mock import patch
        import synthesis
        import time
        from engine import sha,write_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'data'/'synthesis';folder.mkdir(parents=True)
            cards={p:{'evidence_references':[{'page':1,'quote':'original '+p}]} for p in 'abcd'}
            source=folder/'LE02-synthesis-source.json';write_json(source,{'cards':cards})
            state={'phase':'RESPONSE_RECEIVED','deadline':time.time()+60,'source_sha256':sha(source),
                   'task_type':'LITERATURE_SYNTHESIS','request_id':'unique','paper_id':'synthesis','template_version':'v1'}
            write_json(folder/'supervisor-task.json',state)
            hypotheses=[]
            for pair in ('ab','ab','bc','cd','ad'):
                h={k:'Substantive untested hypothesis' for k in synthesis.FIELDS}
                h['sources']=[{'paper_id':p,'page':1,'quote':'original '+p} for p in pair];hypotheses.append(h)
            response={k:v for k,v in state.items() if k not in ('phase','deadline')}
            response.update(cross_paper_synthesis='Comparison of four sources',hypotheses=hypotheses)
            file=folder/'response.json'
            with patch.object(synthesis,'ROOT',root):
                hypotheses[0]['sources'][0]['quote']='invented';write_json(file,response)
                with self.assertRaises(ValueError): synthesis.accept(file)
                hypotheses[0]['sources'][0]['quote']='original a';write_json(file,response)
                self.assertEqual(synthesis.accept(file)['hypotheses'],5)

    def test_history_binding(self):
        from supervisor import response_from_history
        state={'thread_id':'thread','message':'Exact request\nwith context','attachments':[{},{}],
               'response_end_marker':'ARIS_RESPONSE_END unique'}
        history={'thread':{'id':'thread'},'turns':[{'id':'turn','status':'completed','items':[
            {'type':'userMessage','id':'user','content':[{'text':'Exact request with context\n[User attached 2 files; file contents were not included]'}]},
            {'type':'agentMessage','id':'answer','text':'receipt\nARIS\\_RESPONSE\\_END unique'}]}]}
        self.assertEqual(response_from_history(history,state)['response_turn_id'],'turn')
        state['attachments']=[{}]
        history['turns'][0]['items'][0]['content'][0]['text']=history['turns'][0]['items'][0]['content'][0]['text'].replace('2 files','1 file')
        self.assertEqual(response_from_history(history,state)['response_turn_id'],'turn')
        history['turns'][0]['status']='inProgress'
        self.assertIsNone(response_from_history(history,state))
        history['turns'][0]['status']='completed'
        answer=history['turns'][0]['items'].pop()
        self.assertIsNone(response_from_history(history,state))
        history['turns'][0]['items'].append(answer)
        history['thread']['id']='other'
        with self.assertRaises(ValueError): response_from_history(history,state)
        history['thread']['id']='thread';history['turns'][0]['items'][0]['content'][0]['text']='Different request'
        with self.assertRaises(ValueError): response_from_history(history,state)

    def test_evidence(self):
        card={k:[] for k in FIELDS}
        card['key_ideas']=[{'text':'A claim','kind':'author_claim','quote':'real evidence','page':1}]
        self.assertEqual(len(validate_extraction(card,['Some real evidence here.'])),1)
        card['key_ideas'][0]['page']=2
        with self.assertRaises(ValueError): validate_extraction(card,['Some real evidence here.'])
        card['key_ideas'][0].update(page=1,quote='invented evidence')
        with self.assertRaises(ValueError): validate_extraction(card,['Some real evidence here.'])
        card['key_ideas'][0].update(quote='real evidence',kind='confirmed_experiment')
        with self.assertRaises(ValueError): validate_extraction(card,['Some real evidence here.'])

    def test_malformed_claim(self):
        card={k:[] for k in FIELDS}
        for claim in (None,{}, {'text':'claim','kind':'author_claim','quote':1,'page':1},
                      {'text':'claim','kind':'author_claim','quote':'evidence','page':True}):
            card['key_ideas']=[claim]
            with self.assertRaises(ValueError): validate_extraction(card,['evidence'])

    def test_math_whitespace_preserves_symbols(self):
        card={k:[] for k in FIELDS}
        card['assumptions']=[{'text':'Normal innovation','kind':'author_claim','quote':'N ( 0, sigma2 )','page':1}]
        self.assertEqual(len(validate_extraction(card,['N(0, sigma2)'])),1)
        with self.assertRaises(ValueError): validate_extraction(card,['N(0, sigma3)'])

    def test_durable_search_and_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=config() | {'enabled':True}
            engine=Engine(cfg,tmp)
            with engine.db:
                engine.db.execute('INSERT INTO memory VALUES(?,?)',('original.md','Basis momentum hypothesis rejected; R0 only.'))
            engine.db.close()
            engine=Engine(cfg,tmp)
            self.assertEqual(engine.search('basis momentum')[0]['path'],'original.md')
            self.assertEqual(engine.search('"'),[])
            engine.cfg['enabled']=False
            with self.assertRaises(RuntimeError): engine.search('basis')
            engine.db.close()

if __name__=='__main__': unittest.main()
