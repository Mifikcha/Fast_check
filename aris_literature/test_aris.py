"""Runnable protocol/recovery checks, separate from real LE04 scientific acceptance."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch,AsyncMock
from aris import infer_request,normalize,policy,acquire_one,publish,pdf_literal,scientific_card,dispatch
from orchestrator import Orchestrator
from engine import write_json
from engine import FIELDS


class ArisChecks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.o=Orchestrator(self.tmp.name)
        self.addCleanup(self.o.db.close)
        self.o.cfg.update(max_calls=24,max_total_tokens=1800000)
        write_json(self.o.root/'state/owner.json',{'status':'RUN','allow_financial_backtests':False})
        self.budget={'max_model_turns':24,'max_total_tokens':1800000,'calendar_deadline':time.time()+60,'max_pdf_attempts':40}
        write_json(self.o.root/'checkpoints/pilot-budget.json',self.budget)

    def test_natural_language_modes_and_count(self):
        examples={'Покажи состояние исследований':'STATUS','Продолжи обработку':'CONTINUE',
                  'Найди 1000 научных публикаций по волатильности':'DISCOVERY',
                  'Проанализируй накопленную литературу и предложи гипотезы':'SYNTHESIS',
                  'Критически оцени результаты':'REVIEW','Начни исследование':'RESEARCH',
                  'Проанализируй статью':'LITERATURE'}
        for text,mode in examples.items():self.assertEqual(infer_request(text)['mode'],mode)
        self.assertEqual(infer_request('Найди 1000 публикаций')['requested_count'],1000)

    def test_completed_pilot_reuses_evidence_without_new_calls(self):
        with patch('aris.state',return_value={'stage':'complete'}),patch.object(self.o,'run') as run:
            for mode in ('DISCOVERY','LITERATURE'):
                self.assertEqual(dispatch(self.o,{'mode':mode,'requested_count':None})['status'],'HOLD')
            for mode in ('SYNTHESIS','REVIEW'):
                self.assertEqual(dispatch(self.o,{'mode':mode,'requested_count':None})['status'],'COMPLETE')
            run.assert_not_called()

    def test_title_dedup_normalizes_punctuation_case_and_unicode(self):
        self.assertEqual(normalize('HAR—NN: Volatility!'),normalize('har nn volatility'))

    def test_literal_restoration_preserves_original_pdf_characters(self):
        self.assertEqual(pdf_literal('efficient financial filter','An efﬁcient ﬁnancial ﬁlter.'),'efﬁcient ﬁnancial ﬁlter')
        self.assertIsNone(pdf_literal('not significant effect','a signiﬁcant effect'))
        self.assertIsNone(pdf_literal('x2','x²'))
        self.assertIsNone(pdf_literal('financial','ﬁnancial ﬁnancial'))

    def test_scientific_context_is_lossless_and_deduplicates_quotes(self):
        claim={'text':'Actual source finding','kind':'author_claim','page':2,'quote':'Exact original quote'}
        card={k:[] for k in FIELDS};card['research_question']=[claim];card['key_ideas']=[claim]
        compact=scientific_card(card)
        self.assertEqual(len(compact['evidence_references']),1)
        for field in FIELDS:
            restored=[{'text':x['text'],'kind':x['kind'],**compact['evidence_references'][x['evidence_index']]} for x in compact[field]]
            self.assertEqual(restored,card[field])

    def test_owner_hold_and_budget_growth_block_before_dispatch(self):
        policy(self.o)
        self.o.cfg['max_calls']=25
        with self.assertRaises(PermissionError):policy(self.o)
        self.o.cfg['max_calls']=24
        write_json(self.o.root/'state/owner.json',{'status':'HOLD','allow_financial_backtests':False})
        with self.assertRaises(PermissionError):policy(self.o)

    def test_expired_calendar_is_not_reset(self):
        self.budget['calendar_deadline']=time.time()-1
        write_json(self.o.root/'checkpoints/pilot-budget.json',self.budget)
        with self.assertRaises(TimeoutError):policy(self.o)

    def test_expired_acquisition_keeps_original_deadline_without_network(self):
        expiry=time.time()-1
        e=SimpleNamespace(data=self.o.root/'literature',process=AsyncMock())
        s={'papers':[],'candidates':[{'paper_id':'new','metadata':{}}],'candidate_cursor':1,
           'active_candidate':{'index':0,'deadline':expiry}}
        with patch('aris.engine',return_value=e),patch('aris.old_sources',return_value=(set(),set(),set())),patch('aris.save'):
            asyncio.run(acquire_one(self.o,s))
        e.process.assert_not_called()
        job=json.loads((e.data/'new/technical-job.json').read_text(encoding='utf-8'))
        self.assertEqual(job['deadline'],expiry)
        self.assertTrue((e.data/'new/acquisition-failure.json').exists())

    def test_published_paper_survives_restart_without_overwrite(self):
        e=SimpleNamespace(publish_card=unittest.mock.Mock())
        s={'papers':[{'paper_id':'done','stage':'published'}]}
        with patch('aris.engine',return_value=e),patch('aris.sync'),patch('aris.save'):
            publish(self.o,s)
        e.publish_card.assert_not_called();self.assertEqual(s['stage'],'indexing')


if __name__=='__main__':unittest.main()
