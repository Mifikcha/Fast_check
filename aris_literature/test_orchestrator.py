"""Local protocol/security checks; these do not certify model or RAGFlow success."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from engine import ROOT,write_json
from orchestrator import Orchestrator,ROLES,obj
from codex_files import HostTools


class ProtocolChecks(unittest.TestCase):
    def test_reservation_keeps_output_headroom_and_scopes_estimate(self):
        from codex_files import reservation
        review,_=reservation(100000,'BATCH_REVIEW')
        extraction,_=reservation(100000,'LITERATURE_STANDARD')
        self.assertEqual(review,76384)
        self.assertEqual(extraction,149152)

    def test_memory_reference_can_match_second_chunk_of_same_document(self):
        from memory import validate_memory_evidence
        chunks=[{'id':'first','document_id':'doc','canonical_source_path':'canonical.md','content':'First fragment'},
                {'id':'second','document_id':'doc','canonical_source_path':'canonical.md','content':'Real second fragment evidence'}]
        evidence=[{'document_id':'doc','canonical_source_path':'canonical.md','quote':'second fragment evidence'}]
        self.assertEqual(validate_memory_evidence(evidence,chunks)[0]['matched_chunk_id'],'second')
        evidence[0]['document_id']='different'
        with self.assertRaises(ValueError):validate_memory_evidence(evidence,chunks)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.o=Orchestrator(self.temp.name)
        write_json(self.o.root/'state/owner.json',{'status':'RUN','scope':'literature_pilot',
                   'allowed_task_types':list(ROLES),'allow_financial_backtests':False})
        self.source=self.o.root/'literature/source.txt';self.source.write_text('Original evidence',encoding='utf-8')

    def task(self,ident='test',seconds=None,inputs=None):
        return self.o.enqueue('EXECUTOR_PREPARE','Read and inspect source',inputs or [self.source],
                              obj({'valid':{'type':'boolean'}}),ident=ident,seconds=seconds)

    def test_restart_preserves_task_and_deadline(self):
        task=self.task();deadline=task['deadline'];self.o.db.close()
        reopened=Orchestrator(self.temp.name)
        same=reopened.enqueue('EXECUTOR_PREPARE','Changed request must not replace original',[self.source],obj({}),ident='test')
        self.assertEqual(same['deadline'],deadline)
        self.assertEqual(same['input_sha256'],task['input_sha256'])
        reopened.db.close()

    def test_owner_hold_prevents_model_launch(self):
        task=self.task();policy=self.o.owner();policy['status']='HOLD';write_json(self.o.root/'state/owner.json',policy)
        with self.assertRaises(PermissionError):self.o.run(task['task_id'])
        self.assertEqual(self.o.db.execute('SELECT count(*) FROM calls').fetchone()[0],0)
        self.assertEqual(self.o.task(task['task_id'])['deadline'],task['deadline'])

    def test_expired_task_cannot_reset(self):
        task=self.task(seconds=.01);time.sleep(.02)
        with self.assertRaises(TimeoutError):self.o.run(task['task_id'])
        self.assertEqual(self.o.task(task['task_id'])['status'],'INTERRUPTED_BUDGET')
        self.assertEqual(self.o.task(task['task_id'])['deadline'],task['deadline'])

    def test_completed_replay_checks_owner_and_hashes_without_new_turn(self):
        from engine import sha
        task=self.task();response=self.o.root/'responses/completed.json'
        write_json(response,{'saved':True})
        task.update(status='COMPLETE',response=str(response),completed_at=task['deadline']-1,
                    deadline=time.time()-1,output_artifacts=[{'path':str(response),'sha256':sha(response)}])
        task['completed_at']=task['deadline']-1;self.o.save(task)
        self.assertEqual(self.o.run(task['task_id']),{'saved':True})
        request=Path(task['request']);original=request.read_bytes();request.write_text('{}',encoding='utf-8')
        with self.assertRaises(ValueError):self.o.run(task['task_id'])
        request.write_bytes(original)
        policy=self.o.owner();policy['status']='HOLD';write_json(self.o.root/'state/owner.json',policy)
        with self.assertRaises(PermissionError):self.o.run(task['task_id'])
        policy['status']='RUN';write_json(self.o.root/'state/owner.json',policy)
        response.write_text('{}',encoding='utf-8')
        with self.assertRaises(ValueError):self.o.run(task['task_id'])
        write_json(response,{'saved':True});self.source.write_text('tampered',encoding='utf-8')
        with self.assertRaises(ValueError):self.o.run(task['task_id'])
        self.assertEqual(self.o.db.execute('SELECT count(*) FROM calls').fetchone()[0],0)

    def test_input_hash_boundary(self):
        task=self.task();self.source.write_text('modified',encoding='utf-8')
        with self.assertRaises(ValueError):self.o.guard(task)

    def test_unknown_native_usage_blocks_new_inference_but_not_deterministic_work(self):
        task=self.task()
        with self.o.db:self.o.db.execute('INSERT INTO calls(id,task_id,role,model,effort,started,elapsed,status,model_started) VALUES(?,?,?,?,?,?,?,?,?)',
            ('unknown',task['task_id'],'Executor','test','low',time.time(),0,'INTERRUPTED_BUDGET',1))
        with self.assertRaisesRegex(PermissionError,'usage is unreconciled'):self.o.guard(task)
        self.o.guard(task,model=False)

    def test_host_reads_scope_and_write_denial(self):
        task=self.task();host=HostTools(self.o,task)
        result=host.call('aris_file',{'path':str(self.source),'action':'read','offset':0,'length':0})
        self.assertEqual(result['text'],'Original evidence');self.assertTrue(result['complete'])
        owner=self.o.root/'state/owner.json';original=owner.read_bytes()
        with self.assertRaises(PermissionError):host.call('aris_file',{'path':str(owner),'action':'probe_write','offset':0,'length':0})
        self.assertEqual(original,owner.read_bytes())
        with self.assertRaises(PermissionError):host.call('aris_file',{'path':str(Path.home()/'.codex/auth.json'),'action':'read','offset':0,'length':0})

    def test_no_silent_truncation(self):
        self.source.write_text('x'*200001,encoding='utf-8');host=HostTools(self.o,self.task())
        with self.assertRaises(ValueError):host.call('aris_file',{'path':str(self.source),'action':'read','offset':0,'length':0})
        result=host.call('aris_file',{'path':str(self.source),'action':'read','offset':4,'length':20})
        self.assertEqual(result['text'],'x'*20);self.assertFalse(result['complete']);self.assertEqual(result['total_characters'],200001)

    def test_actual_original_card_through_host_validator(self):
        old=ROOT/'data/c35510bcccbf346c38c1';card=old/'card.json';pdf=old/'original.pdf'
        if not card.exists():self.skipTest('Local scientific fixture unavailable')
        host=HostTools(self.o,self.task(inputs=[card,pdf]))
        result=host.call('aris_check_card',{'card_path':str(card),'pdf_path':str(pdf)})
        self.assertEqual(result['claim_count'],112);self.assertTrue(result['valid'])

    def test_two_roles_and_bounded_launch_accounting(self):
        self.assertEqual(set(self.o.cfg['agents']),{'Executor','Supervisor'})
        task=self.task();self.o.cfg['max_calls']=1
        with self.o.db:self.o.db.execute('INSERT INTO calls(id,task_id,role,model,effort,started,elapsed,status,model_started) VALUES(?,?,?,?,?,?,?,?,?)',
              ('startup',task['task_id'],'Executor','test','low',time.time(),0,'FAILED',0))
        self.o.guard(task)
        with self.o.db:self.o.db.execute('UPDATE calls SET model_started=1 WHERE id=?',('startup',))
        with self.assertRaises(TimeoutError):self.o.guard(task)

    def tearDown(self):
        try:self.o.db.close()
        except Exception:pass


if __name__=='__main__':unittest.main()
