import json
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from research_loop import parse_control, parse_copied_reply, parse_human_summary, packet, relay_wire_message, safe_artifacts, validate_artifact_package, prepare_attachments, RunLock, approved_classic_request, CLASSIC_APP, Controller, budget_status, active_deadline, final_summary_reserve, chat_identity, remaining_compute_seconds, artifact_receipt_expectation, validate_artifact_receipt, terminate_process_tree, run_managed_child, issue_execution_permit, consume_execution_permit, REQUIRED_SUPERVISOR_PROJECT_ID, REQUIRED_SUPERVISOR_CONVERSATION_ID
import aris_science
import research_loop
import relay_smoke_test


def test_control_is_only_from_latest_assistant_and_bound_to_request():
    value = {'request_id': 'r1', 'action': 'task', 'task': 'measure the null'}
    text = 'Вы сказали:\n<ARIS_CONTROL>{}</ARIS_CONTROL>\nChatGPT сказал:\n' + packet(value)
    assert parse_control(text, 'r1') == value
    assert parse_control(text, 'other') is None
    assert parse_control('ChatGPT сказал:\n'+packet(value)[:-20], 'r1') is None
    assert parse_control('Вы сказали:\n'+packet(value), 'r1') is None
    assert parse_control(text+'\nВы сказали:\nnew goal', 'r1') is None


def test_supervisor_identity_accepts_new_thread_only_inside_saved_project():
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':'6b1c201c-3b9c-83eb-b72c-525b0bd0dc24'}
    controller.validate_supervisor_identity()
    assert controller.supervisor_identity_matches({'url':
        'https://chatgpt.com/g/'+REQUIRED_SUPERVISOR_PROJECT_ID+'/c/'+controller.config['supervisor_conversation_id']})
    assert not controller.supervisor_identity_matches({'url':
        'https://chatgpt.com/g/other-project/c/'+controller.config['supervisor_conversation_id']})
    controller.config['supervisor_conversation_id']='invalid'
    with pytest.raises(RuntimeError,match='identity mismatch'):
        controller.validate_supervisor_identity()


def test_control_accepts_markdown_escaped_app_history():
    value={'type':'ARIS_CONTROL','research_id':'r','request_id':'q','iteration':1,
           'status':'continue','task':'synthetic arithmetic check: compute 173*29+17'}
    rendered=packet(value).replace('_',r'\_').replace('*',r'\*')
    assert parse_control('ChatGPT said:\n'+rendered,'q','r',1)['task']==value['task']


def test_control_preserves_json_escaped_windows_paths():
    value={'type':'ARIS_CONTROL','research_id':'r','request_id':'q','iteration':1,
           'status':'continue','action':'task','task':r'HISTORY-02: inventory G:\Hope\_YA_XYEV_SOSYN'}
    parsed=parse_control('ChatGPT said:\n'+packet(value),'q','r',1)
    assert parsed['task']==value['task']


def test_relay_message_is_ascii_on_wire_and_losslessly_decodable():
    original='Задача: проверь 173*29+17\nКлюч: руководитель'
    wire=relay_wire_message(original)
    encoded=wire.split('\n',2)[2]
    assert wire.isascii() and json.loads(encoded)==original


def test_invalid_or_empty_tasks_are_not_executable():
    with pytest.raises(ValueError):
        parse_control('ChatGPT сказал:\n'+packet({'request_id':'r','action':'task','task':''}), 'r')
    with pytest.raises(ValueError):
        parse_control('ChatGPT сказал:\n'+packet({'request_id':'r','action':'shell','task':'x'}), 'r')


def test_control_is_bound_to_research_request_and_iteration():
    value={'type':'ARIS_CONTROL','research_id':'r1','request_id':'q1','iteration':2,
           'status':'continue','task':'synthetic check'}
    text='ChatGPT сказал:\n'+packet(value)
    assert parse_control(text,'q1','r1',2)['action']=='continue'
    assert parse_control(text,'q1','other',2) is None
    assert parse_control(text,'other','r1',2) is None
    assert parse_control(text,'q1','r1',1) is None


def test_supervisor_technical_fix_requires_explicit_file_scope():
    value = {'request_id':'r','action':'technical_fix','task':'fix stale budget reporting',
             'files':['aris_desktop/research_loop.py']}
    assert parse_control('ChatGPT сказал:\n'+packet(value), 'r') == value
    value.pop('files')
    with pytest.raises(ValueError,match='allowed files'):
        parse_control('ChatGPT сказал:\n'+packet(value), 'r')
    value['files'] = ['../outside.py']
    with pytest.raises(ValueError,match='workspace-relative'):
        parse_control('ChatGPT сказал:\n'+packet(value), 'r')


def test_budget_uses_absolute_deadline_and_separates_elapsed_from_remaining():
    budget = budget_status({'started_at_epoch':1000,'deadline':1600}, now=1300)
    assert budget['elapsed_calendar_seconds'] == 300
    assert budget['remaining_seconds'] == 300
    assert budget['absolute_deadline_utc'] == '1970-01-01T00:26:40Z'


def test_owner_authorized_unlimited_calendar_budget_keeps_only_compute_limits():
    state={'started_at_epoch':1000,'calendar_time_unlimited':True,
           'deadline':None,'absolute_deadline':None,'science_deadline':None}
    status=budget_status(state,now=1300)
    assert status['absolute_deadline_utc'] is None
    assert status['science_deadline_utc'] is None
    assert status['remaining_seconds'] is None
    assert status['elapsed_calendar_seconds']==300
    assert active_deadline(state)==float('inf')


def test_one_supervisor_task_keeps_its_compute_budget_across_retries():
    state={'task_compute_budget_seconds':600,'task_compute_used_seconds':400}
    assert remaining_compute_seconds(state)==200
    state['task_compute_used_seconds']=776.992
    assert remaining_compute_seconds(state)==0


def test_execution_permit_is_bound_to_one_exact_task_and_request():
    state={'task_compute_request_id':'supervisor-plan-1','round':1}
    permit=issue_execution_permit(state,'compute 173*29+17','supervisor-plan-1',1)
    assert permit['consumed'] is False
    with pytest.raises(PermissionError,match='unused supervisor permit'):
        consume_execution_permit(state,'compute 173*29+17','wrong-request',1)
    with pytest.raises(PermissionError,match='unused supervisor permit'):
        consume_execution_permit(state,'next experiment','supervisor-plan-1',2)
    token=consume_execution_permit(state,'compute 173*29+17','supervisor-plan-1',1)
    assert token==permit['token'] and permit['consumed'] is True
    with pytest.raises(PermissionError,match='unused supervisor permit'):
        consume_execution_permit(state,'compute 173*29+17','supervisor-plan-1',1)


def test_executor_cannot_start_without_current_supervisor_permit(tmp_path):
    controller=Controller.__new__(Controller)
    controller.run_id='ARIS-TEXT-GATE-TEST'
    controller.directory=tmp_path
    controller.state={'round':1,'task':'agent-authored task',
                      'task_compute_request_id':'missing-supervisor-request'}
    with pytest.raises(PermissionError,match='unused supervisor permit'):
        controller.worker()
    assert not list((tmp_path/'iteration-1').glob('executor-report.json'))


def test_windows_timeout_terminates_executor_and_child_process(tmp_path):
    if os.name!='nt':
        pytest.skip('Windows process-tree termination is platform-specific')
    child_pid_file=tmp_path/'child.pid'
    script=('import subprocess,sys,time; '
            f'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
            f'open({str(child_pid_file)!r},"w").write(str(p.pid)); time.sleep(60)')
    process=subprocess.Popen([sys.executable,'-c',script],creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        deadline=time.monotonic()+5
        while not child_pid_file.exists() and time.monotonic()<deadline: time.sleep(.05)
        assert child_pid_file.exists()
        child_pid=int(child_pid_file.read_text())
        terminate_process_tree(process)
        assert process.poll() is not None
        listing=subprocess.run(['tasklist','/FO','CSV','/NH','/FI',f'PID eq {child_pid}'],capture_output=True,text=True)
        assert not any(row.split(',')[1].strip().strip('"')==str(child_pid)
                       for row in listing.stdout.splitlines() if row.startswith('"'))
    finally:
        if process.poll() is None: terminate_process_tree(process)


def test_target_identity_requires_both_project_and_conversation_ids():
    url=f'https://chatgpt.com/g/{REQUIRED_SUPERVISOR_PROJECT_ID}-pvgus-i-vse-takoe/c/{REQUIRED_SUPERVISOR_CONVERSATION_ID}'
    assert chat_identity(url)==(REQUIRED_SUPERVISOR_PROJECT_ID,REQUIRED_SUPERVISOR_CONVERSATION_ID)
    assert chat_identity(url.replace(REQUIRED_SUPERVISOR_CONVERSATION_ID,'6b191e21-adcc-83ed-91ab-7ace66b9c830')) != (REQUIRED_SUPERVISOR_PROJECT_ID,REQUIRED_SUPERVISOR_CONVERSATION_ID)
    assert chat_identity('https://chatgpt.com/c/'+REQUIRED_SUPERVISOR_CONVERSATION_ID)==(None,None)


def test_unavailable_supervisor_transport_is_terminal_not_ready(monkeypatch,tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    class State:
        value={'created':'2026-01-01T00:00:00Z'}
        def start_run(self,*args,**kwargs): return self.value
        def load_run(self,*args): return self.value
        def _save(self,root,ident,value): self.value=value
    class BrokenDesktop:
        def __init__(self,*args): raise RuntimeError('transport unavailable')
    monkeypatch.setattr(research_loop,'Desktop',BrokenDesktop)
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,'infrastructure_ready':False}
    controller.rs=State(); controller.wiki=None; controller.desktop=None
    controller.worker=lambda: pytest.fail('A compute task must not start without the supervisor transport')
    result=controller.run('ARIS-INFRA-TEST-transport',goal='acceptance',rounds=1,
                          minutes=2,worker_timeout=600,infrastructure_test=True)
    assert result['phase']=='not_ready'
    assert result['local_status']=='NOT_READY'
    assert result['reason']=='supervisor_transport_unavailable'


def test_attached_csv_receipt_must_match_private_content_facts(tmp_path):
    path=tmp_path/'primary.csv'
    path.write_text('day,amount\n1,7\n2,913\n',encoding='utf-8')
    expected=artifact_receipt_expectation([path])
    assert expected=={'file':'primary.csv','data_rows':2,'last_column':'amount','last_value':'913'}
    assert validate_artifact_receipt({'artifact_receipt':expected},expected)
    assert not validate_artifact_receipt({'artifact_receipt':{**expected,'last_value':'7'}},expected)
    assert not validate_artifact_receipt({},expected)


def test_computer_use_receipt_requires_exact_target_and_original_files():
    attachments=[{'name':'primary.csv','bytes':17,'sha256':'a'*64,'local_path':'C:/tmp/primary.csv'}]
    receipt={'operation_id':'op','request_id':'req','delivered':True,'message_id':'msg',
        'observed_url':f'https://chatgpt.com/g/{REQUIRED_SUPERVISOR_PROJECT_ID}-pvgus/c/{REQUIRED_SUPERVISOR_CONVERSATION_ID}',
        'project_id':REQUIRED_SUPERVISOR_PROJECT_ID,'thread_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'attachments':[{'name':'primary.csv','bytes':17,'sha256':'a'*64}]}
    validate=research_loop.validate_computer_use_receipt
    assert validate(receipt,'op','req',REQUIRED_SUPERVISOR_CONVERSATION_ID,
                    REQUIRED_SUPERVISOR_PROJECT_ID,attachments)
    assert not validate({**receipt,'thread_id':'other'},'op','req',
                        REQUIRED_SUPERVISOR_CONVERSATION_ID,REQUIRED_SUPERVISOR_PROJECT_ID,attachments)
    assert not validate({**receipt,'attachments':[]},'op','req',
                        REQUIRED_SUPERVISOR_CONVERSATION_ID,REQUIRED_SUPERVISOR_PROJECT_ID,attachments)
    assert not validate({**receipt,'delivered':False},'op','req',
                        REQUIRED_SUPERVISOR_CONVERSATION_ID,REQUIRED_SUPERVISOR_PROJECT_ID,attachments)


def test_browser_upload_receipt_binds_files_destination_and_exact_message():
    attachments=[{'name':'primary.csv','bytes':17,'sha256':'a'*64,'local_path':'C:/tmp/primary.csv'}]
    message='[ARIS_REQ req]\nreview the attached evidence'
    receipt={'transport':'browser-filechooser','operation_id':'op','request_id':'req','delivered':True,
        'message_id':'msg','message_sha256':research_loop.hashlib.sha256(message.encode()).hexdigest(),
        'observed_url':f'https://chatgpt.com/g/{REQUIRED_SUPERVISOR_PROJECT_ID}-pvgus/c/{REQUIRED_SUPERVISOR_CONVERSATION_ID}',
        'project_id':REQUIRED_SUPERVISOR_PROJECT_ID,'thread_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'attachments':[{'name':'primary.csv','bytes':17,'sha256':'a'*64}]}
    validate=research_loop.validate_browser_send_receipt
    assert validate(receipt,'op','req',REQUIRED_SUPERVISOR_CONVERSATION_ID,
                    REQUIRED_SUPERVISOR_PROJECT_ID,attachments,message)
    assert not validate({**receipt,'message_sha256':'0'*64},'op','req',
                        REQUIRED_SUPERVISOR_CONVERSATION_ID,REQUIRED_SUPERVISOR_PROJECT_ID,attachments,message)
    assert not validate({**receipt,'transport':'native-picker'},'op','req',
                        REQUIRED_SUPERVISOR_CONVERSATION_ID,REQUIRED_SUPERVISOR_PROJECT_ID,attachments,message)


def test_browser_attachment_send_seeds_one_shot_relay_without_a_second_send(tmp_path):
    path=tmp_path/'browser-send.json'
    message='[ARIS_REQ req] attached review'
    relay_smoke_test.prepare_exchange(path,'req','thread','project',message,'[ARIS_REQ req]')
    pending={'id':'req','browser_attachment_receipt':{'operation_id':'browser-op',
        'thread_id':'thread','project_id':'project','message_id':'message-1',
        'attachments':[{'name':'primary.csv','bytes':17,'sha256':'a'*64}]}}
    research_loop.record_browser_send_in_relay(path,pending)
    state=relay_smoke_test._read_state(path)
    assert state['phase']=='SENT_CONFIRMED'
    assert state['send_calls']==1
    assert state['send_receipt']['operation']=='UPLOAD_AND_SEND'
    read=relay_smoke_test.issue_command(path,'READ',now=time.time()+2.1)
    assert read['operation']=='READ'
    research_loop.record_browser_send_in_relay(path,pending)
    state=relay_smoke_test._read_state(path)
    assert state['phase']=='RESPONSE_PENDING'
    assert state['send_calls']==1
    with pytest.raises(RuntimeError,match='still pending'):
        relay_smoke_test.issue_command(path,'SEND',now=time.time()+2.2)


def test_browser_upload_batches_preserve_many_unique_files_and_reject_collisions():
    attachments=[{'name':f'file-{index}.txt','bytes':index,'sha256':str(index)*64}
                 for index in range(12)]
    batches=research_loop.browser_upload_batches(attachments)
    assert [len(batch) for batch in batches]==[10,2]
    assert [item for batch in batches for item in batch]==attachments
    with pytest.raises(ValueError,match='unique'):
        research_loop.browser_upload_batches([{'name':'Data.csv'},{'name':'data.CSV'}])
    with pytest.raises(ValueError,match='1–10'):
        research_loop.browser_upload_batches(attachments,batch_size=11)


def test_browser_upload_rechecks_local_files_after_prepare(tmp_path):
    path=tmp_path/'artifact.txt'; path.write_text('before',encoding='utf-8')
    item={'name':path.name,'bytes':path.stat().st_size,'sha256':research_loop.sha256_file(path),
          'local_path':str(path)}
    research_loop.assert_attachments_unchanged([item])
    path.write_text('after',encoding='utf-8')
    with pytest.raises(RuntimeError,match='changed after preparation'):
        research_loop.assert_attachments_unchanged([item])


def test_infrastructure_resume_keeps_saved_single_round_count(monkeypatch,tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    deadline=time.time()+120
    saved={'goal':'acceptance','round':1,'max_rounds':1,'deadline':deadline,
        'absolute_deadline':deadline,'science_deadline':deadline-30,
        'human_summary_reserve_seconds':30,'worker_timeout':600,'phase':'plan',
        'completed':0,'infrastructure_test':True,'pending':None,
        'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'timing':{'agent_active_seconds':0,'compute_seconds':0,
                  'supervisor_wait_seconds':0,'technical_operations_seconds':0}}
    class State:
        value={'created':'2026-01-01T00:00:00Z','controller':saved}
        def start_run(self,*args,**kwargs): return self.value
        def load_run(self,*args): return self.value
        def _save(self,root,ident,value): self.value=value
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'infrastructure_ready':False,'text_transport':'app-file-relay'}
    controller.rs=State(); controller.wiki=None; controller.desktop=None
    controller.validate_supervisor_identity=lambda:None
    controller.check_budget=lambda:(_ for _ in ()).throw(RuntimeError('resume reached plan'))
    with pytest.raises(RuntimeError,match='resume reached plan'):
        controller.run('ARIS-INFRA-TEST-resume',minutes=20,
                       worker_timeout=600,infrastructure_test=True)
    assert controller.state['max_rounds']==1
    assert controller.state['absolute_deadline']==deadline


def test_resume_rejects_conflicting_rounds_and_expired_runs(monkeypatch,tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    saved={'goal':'research','round':2,'max_rounds':12,'deadline':time.time()+120,
        'absolute_deadline':time.time()+120,'science_deadline':time.time()+90,
        'phase':'plan','completed':1,'task_compute_budget_seconds':1800,
        'task_compute_used_seconds':47.5,'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    class State:
        value={'controller':saved}
        def load_run(self,*args): return self.value
        def start_run(self,*args,**kwargs): pytest.fail('A saved run must not be recreated')
        def _save(self,root,ident,value): self.value=value
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'infrastructure_ready':False,'text_transport':'app-file-relay'}
    controller.rs=State(); controller.validate_supervisor_identity=lambda:None
    controller.desktop=None; controller.wiki=None
    with pytest.raises(ValueError,match='Explicit rounds conflicts'):
        controller.run('saved-research',rounds=3)
    controller.config['infrastructure_ready']=True
    controller.check_budget=lambda:(_ for _ in ()).throw(RuntimeError('saved run reached plan'))
    with pytest.raises(RuntimeError,match='saved run reached plan'):
        controller.run('saved-research')
    assert controller.state['max_rounds']==12
    assert controller.state['absolute_deadline']==saved['absolute_deadline']
    assert controller.state['task_compute_used_seconds']==47.5
    terminal_state=controller.run('saved-research')
    assert terminal_state['phase']=='technical_fix_required'
    assert terminal_state['lifecycle_closed'] is True
    expired_root=tmp_path/'expired-run-root'
    expired_root.mkdir()
    monkeypatch.setattr(research_loop,'ROOT',expired_root)
    expired_saved=dict(saved,science_deadline=time.time()-1,phase='plan')
    controller.rs=State(); controller.rs.value={'controller':expired_saved}
    with pytest.raises(TimeoutError,match='original deadline'):
        controller.run('expired-research')
    assert saved['task_compute_used_seconds']==47.5


def test_owner_authorized_resume_archives_old_deadlines_and_disables_calendar_cutoff(monkeypatch,tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    saved={'goal':'research','round':1,'max_rounds':12,'deadline':time.time()-30,
        'absolute_deadline':time.time()-30,'science_deadline':time.time()-60,
        'phase':'plan','completed':0,'task_compute_budget_seconds':1800,
        'task_compute_used_seconds':0.0,'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    class State:
        value={'controller':saved}
        def load_run(self,*args): return self.value
        def start_run(self,*args,**kwargs): pytest.fail('A saved run must not be recreated')
        def _save(self,root,ident,value): self.value=value
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,
        'text_workflow_ready':True,'infrastructure_ready':False,'text_transport':'app-file-relay'}
    controller.rs=State(); controller.validate_supervisor_identity=lambda:None
    controller.desktop=None; controller.wiki=None
    controller.check_budget=lambda:(_ for _ in ()).throw(RuntimeError('resumed without calendar limit'))
    with pytest.raises(RuntimeError,match='resumed without calendar limit'):
        controller.run('saved-research',calendar_unlimited=True)
    assert saved['calendar_time_unlimited'] is True
    assert saved['historical_deadlines']['absolute_deadline'] is not None
    assert saved['absolute_deadline'] is None and saved['science_deadline'] is None


def test_relay_read_rejects_truncated_or_mismatched_history(tmp_path):
    request_id='ARIS-INFRA-TEST-bad-receipt-1-plan-request'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}]\n'+('data-'*600)+' Ω\nARIS_CONTROL_BEGIN\n{"x":1}\nARIS_CONTROL_END'
    relay_dir=tmp_path/'runs'/'ARIS-INFRA-TEST-bad-receipt'/'app-relay'
    state_path=relay_dir/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                     f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(state_path,'READ')
    command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],thread,project)
    base={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,
        'snapshot':{'thread':{'id':thread,'kind':'chatgpt','projectId':project},
            'turns':[{'id':'turn-1','status':'completed','items':[
                {'type':'userMessage','text':message[:-40]},
                {'type':'agentMessage','text':'approved'}]}]}}
    with pytest.raises(ValueError,match='exact Python-issued message'):
        relay_smoke_test.accept_history(state_path,base)

    for field,value in [('request_id','wrong-request'),('thread_id','wrong-thread')]:
        bad=dict(base,**{field:value})
        with pytest.raises(ValueError,match='does not match pending Python command'):
            relay_smoke_test.accept_history(state_path,bad)


def test_relay_accepts_only_exact_prefix_when_first_party_read_hits_output_cap(tmp_path):
    request_id='ARIS-review-output-cap'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}]\n'+('evidence-'*80)
    cap=160
    state_path=tmp_path/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                      f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(state_path,'READ')
    command['maxOutputCharsPerItem']=cap
    relay_smoke_test.atomic_json(state_path,relay_smoke_test._read_state(state_path) | {'pending_command':command})
    command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.atomic_json(command_path,command)
    relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],thread,project)
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,
        'snapshot':{'thread':{'id':thread,'kind':'chatgpt','projectId':project},'turns':[{
            'id':'turn','status':'completed','items':[
                {'type':'userMessage','text':message[:cap]},
                {'type':'agentMessage','text':'ARIS_CONTROL with this request id'}]}]}}
    accepted=relay_smoke_test.accept_history(state_path,receipt)
    assert accepted['phase']=='RESPONSE_RECEIVED'
    assert accepted['message_match_mode']=='truncated_prefix'
    assert accepted['observed_user_message_chars']==cap
    assert accepted['expected_user_message_chars']==len(message)

    tampered=dict(receipt)
    tampered['operation_id']='different-operation'
    with pytest.raises(ValueError,match='does not match pending Python command'):
        relay_smoke_test.accept_history(state_path,tampered)


@pytest.mark.parametrize('with_truncated_flag',[False,True])
def test_relay_never_accepts_truncated_supervisor_response_as_complete(tmp_path,with_truncated_flag):
    request_id='ARIS-long-response-truncated'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID; project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}] read and summarize the synthetic files'
    end_marker=f'ARIS_RESPONSE_END {request_id}'
    path=tmp_path/(request_id+'.json')
    relay_smoke_test.prepare_exchange(path,request_id,thread,project,message,
        f'[ARIS_REQ {request_id}]',30,0,response_end_marker=end_marker)
    relay_smoke_test.record(path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(path,'READ')
    command['maxOutputCharsPerItem']=20000
    relay_smoke_test.atomic_json(path,relay_smoke_test._read_state(path)|{'pending_command':command})
    command_path=path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.atomic_json(command_path,command)
    relay_smoke_test.authorize_execution(path,command_path,command['operation_id'],thread,project)
    assistant_item={'type':'agentMessage','id':'assistant-long','text':'x'*20000}
    if with_truncated_flag: assistant_item['truncated']=True
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,'snapshot':{
            'thread':{'id':thread,'kind':'chatgpt','projectId':project},'turns':[{
                'id':'turn-long','status':'completed','items':[
                    {'type':'userMessage','id':'user-long','text':message},
                    assistant_item]}]}}
    state=relay_smoke_test.accept_history(path,receipt)
    assert state['phase']=='RESPONSE_PENDING'
    assert state['response_incomplete'] is True and state['response_truncated'] is True
    assert state['response_assistant_message_id']=='assistant-long'
    assert state['response_incomplete_reason']=='read_item_truncated'
    assert 'response' not in state


def test_relay_requires_response_end_marker_as_final_nonempty_line(tmp_path):
    request_id='ARIS-response-end-marker-required'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID; project=REQUIRED_SUPERVISOR_PROJECT_ID
    marker=f'[ARIS_REQ {request_id}]'; end_marker=f'ARIS_RESPONSE_END {request_id}'
    path=tmp_path/(request_id+'.json')
    message=marker+' read the synthetic probe'
    relay_smoke_test.prepare_exchange(path,request_id,thread,project,message,marker,30,0,
        response_end_marker=end_marker)
    relay_smoke_test.record(path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(path,'READ')
    command_path=path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.atomic_json(command_path,command)
    relay_smoke_test.authorize_execution(path,command_path,command['operation_id'],thread,project)
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,'snapshot':{
            'thread':{'id':thread,'kind':'chatgpt','projectId':project},'turns':[{
                'id':'turn-marker','status':'completed','items':[
                    {'type':'userMessage','id':'user-marker','text':message},
                    {'type':'agentMessage','id':'assistant-marker',
                     'text':f'body\n{end_marker}\nextra text'}]}]}}
    state=relay_smoke_test.accept_history(path,receipt)
    assert state['phase']=='RESPONSE_PENDING'
    assert state['response_incomplete'] is True and state['response_truncated'] is False
    assert state['response_incomplete_reason']=='missing_end_marker'


@pytest.mark.parametrize('response_length',[20000,25000])
def test_browser_full_response_fallback_validates_hash_thread_and_turn(monkeypatch,tmp_path,response_length):
    request_id='ARIS-browser-full-response'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID; project=REQUIRED_SUPERVISOR_PROJECT_ID
    marker=f'[ARIS_REQ {request_id}]'; end_marker=f'ARIS_RESPONSE_END {request_id}'
    relay_dir=tmp_path/'runs'/request_id/'app-relay'; relay_dir.mkdir(parents=True)
    path=relay_dir/(request_id+'.json')
    relay_smoke_test.prepare_exchange(path,request_id,thread,project,
        marker+' inspect synthetic payload',marker,30,0,response_end_marker=end_marker)
    relay_smoke_test.record(path,'RESPONSE_PENDING',send_calls=1,response_incomplete=True,
        response_truncated=True,response_limit=20000,response_truncated_chars=20000,
        response_turn_id='turn-long',response_user_message_id='user-long',
        response_assistant_message_id='assistant-long')
    ending='\n'+end_marker
    remaining=response_length-len(ending)
    full=('αβγ🙂'*(remaining//4))+'z'*(remaining%4)+ending
    assert len(full)==response_length
    response_hash=research_loop.hashlib.sha256(full.encode('utf-8')).hexdigest()
    controller=Controller.__new__(Controller)
    controller.directory=relay_dir.parent; controller.state={'calendar_time_unlimited':True,
        'deadline':None,'absolute_deadline':None}; controller.check_budget=lambda:None
    def write_receipt():
        handoff=relay_smoke_test._read_state(path)['browser_history_handoff']
        receipt={'transport':'browser-visible-dom','operation_id':handoff['operation_id'],
            'request_id':request_id,'thread_id':thread,'project_id':project,
            'observed_url':f'https://chatgpt.com/g/{project}-pvgus/c/{thread}',
            'turn_id':'turn-long','user_message_id':'user-long','assistant_message_id':'assistant-long',
            'turn_status':'completed','truncated':False,'user_message_text':marker+' inspect synthetic payload',
            'assistant_message_text':full,'assistant_message_sha256':response_hash}
        Path(handoff['receipt_path']).write_text(json.dumps(receipt),encoding='utf-8')
    controller.check_budget=write_receipt
    result=controller.read_truncated_response_via_browser(path,{'id':request_id},marker)
    assert result==full
    accepted=relay_smoke_test._read_state(path)
    assert accepted['phase']=='RESPONSE_RECEIVED'
    assert accepted['response_sha256']==response_hash
    bad={'transport':'browser-visible-dom','operation_id':'other','request_id':request_id,
        'thread_id':thread,'project_id':project,'observed_url':'https://chatgpt.com/c/other',
        'turn_id':'turn-long','user_message_id':'user-long','assistant_message_id':'assistant-long',
        'turn_status':'completed','truncated':False,'user_message_text':marker,
        'assistant_message_text':full,'assistant_message_sha256':response_hash}
    assert not research_loop.validate_browser_history_receipt(bad,{'operation_id':'other'},
        accepted,marker)
    bad_marker={'transport':'browser-visible-dom',
        'operation_id':accepted['browser_history_handoff']['operation_id'],
        'request_id':request_id,'thread_id':thread,'project_id':project,
        'observed_url':f'https://chatgpt.com/g/{project}-pvgus/c/{thread}',
        'turn_id':'turn-long','user_message_id':'user-long','assistant_message_id':'assistant-long',
        'turn_status':'completed','truncated':False,'user_message_text':marker+' inspect synthetic payload',
        'assistant_message_text':full+'\nextra',
        'assistant_message_sha256':research_loop.hashlib.sha256((full+'\nextra').encode('utf-8')).hexdigest()}
    assert not research_loop.validate_browser_history_receipt(bad_marker,
        accepted['browser_history_handoff'],accepted,marker)


def test_relay_exchange_returns_durable_response_after_poll_deadline(tmp_path):
    request_id='ARIS-expired-response-recovery'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    relay_dir=tmp_path/'runs'/request_id/'app-relay'
    relay_dir.mkdir(parents=True)
    state_path=relay_dir/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,
        f'[ARIS_REQ {request_id}]\nreview evidence',f'[ARIS_REQ {request_id}]',30,0)
    state=relay_smoke_test._read_state(state_path)
    state.update(phase='RESPONSE_RECEIVED',response='validated supervisor response',
                 deadline=time.time()-1)
    relay_smoke_test.atomic_json(state_path,state)
    controller=object.__new__(Controller)
    controller.run_id=request_id
    controller.directory=relay_dir.parent
    controller.state={'calendar_time_unlimited':True,'deadline':None,'absolute_deadline':None}
    assert controller.relay_exchange({'id':request_id,'message':state['message']},
                                     f'[ARIS_REQ {request_id}]')=='validated supervisor response'


def test_relay_history_accepts_markdown_rendering_of_inline_code_without_weakening_content_check(tmp_path):
    request_id='ARIS-markdown-rendering'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}]\nRead `results.json` and confirm `next_task`.'
    state_path=tmp_path/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                      f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(state_path,'READ')
    command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],thread,project)
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,
        'snapshot':{'thread':{'id':thread,'kind':'chatgpt'},'turns':[{
            'id':'turn','status':'completed','items':[
                {'type':'userMessage','text':f'[ARIS_REQ {request_id}]\nRead results.json and confirm next_task.'},
                {'type':'agentMessage','text':'ack'}]}]}}
    assert relay_smoke_test.accept_history(state_path,receipt)['response']=='ack'


def test_relay_history_accepts_double_escaped_pinned_windows_path_only(tmp_path):
    request_id='ARIS-path-escape-rendering'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}]\\nInventory G:\\Hope\\_YA_XYEV_SOSYN.'
    state_path=tmp_path/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                      f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(state_path,'READ')
    command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],thread,project)
    rendered=message.replace(r'G:\\Hope\\_YA_XYEV_SOSYN',r'G:\Hope\_YA_XYEV_SOSYN')
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,
        'snapshot':{'thread':{'id':thread,'kind':'chatgpt'},'turns':[{
            'id':'turn','status':'completed','items':[
                {'type':'userMessage','text':rendered},{'type':'agentMessage','text':'ack'}]}]}}
    assert relay_smoke_test.accept_history(state_path,receipt)['response']=='ack'


def test_relay_read_retries_partial_receipt_and_requests_full_history(monkeypatch,tmp_path):
    run_id='ARIS-INFRA-TEST-relay-receipt'
    request_id=run_id+'-1-plan-request'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=(f'[ARIS_REQ {request_id}]\nsynthetic acceptance Ω 🚀\r\n'
             'ARIS_CONTROL_BEGIN\n{"special":"\\u263a"}\nARIS_CONTROL_END\n'
             +('x'*3000))
    relay_dir=tmp_path/'runs'/run_id/'app-relay'
    state_path=relay_dir/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                     f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    controller=Controller.__new__(Controller)
    controller.run_id=run_id
    controller.directory=state_path.parent.parent
    controller.config={'supervisor_conversation_id':thread,'supervisor_project_id':project,
                       'text_transport':'app-file-relay'}
    controller.state={'deadline':time.time()+30,'absolute_deadline':time.time()+30}
    sleeps=[]
    def authorize_and_create_partial():
        command=relay_smoke_test._read_state(state_path)['pending_command']
        command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
        assert command['maxOutputCharsPerItem']==20000
        relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],thread,project)
        receipt_path=command_path.with_suffix('.receipt.json')
        snapshot={'thread':{'id':thread,'kind':'chatgpt','projectId':project},
            'turns':[{'id':'turn-1','status':'completed','items':[
                {'type':'userMessage','text':message},{'type':'agentMessage','text':'approved'}]}]}
        receipt={'operation':'READ','operation_id':command['operation_id'],
            'request_id':request_id,'thread_id':thread,'project_id':project,
            'snapshot':snapshot}
        receipt_path.with_suffix('.receipt.tmp').write_text('{',encoding='utf-8')
        return receipt_path,json.dumps(receipt,ensure_ascii=False)
    receipt_info={}
    def check_budget():
        if not receipt_info:
            receipt_info['path'],receipt_info['json']=authorize_and_create_partial()
    controller.check_budget=check_budget
    def sleep(_):
        sleeps.append(1)
        if len(sleeps)==2:
            temporary=receipt_info['path'].with_suffix('.receipt.tmp')
            temporary.write_text(receipt_info['json'],encoding='utf-8')
            os.replace(temporary,receipt_info['path'])
    monkeypatch.setattr(research_loop.time,'sleep',sleep)
    result=controller.relay_exchange({'id':request_id,'message':message},
                                     f'[ARIS_REQ {request_id}]')
    assert result=='approved'
    accepted=relay_smoke_test._read_state(state_path)
    assert accepted['phase']=='RESPONSE_RECEIVED'
    assert accepted['read_receipt']['snapshot']['turns'][0]['items'][0]['text']==message
    with pytest.raises(ValueError,match='pending Python command'):
        relay_smoke_test.accept_history(state_path,accepted['read_receipt'])


def test_relay_corrupt_send_receipt_recovers_by_read_without_resending(monkeypatch,tmp_path):
    run_id='ARIS-INFRA-TEST-corrupt-send-receipt'
    request_id=run_id+'-plan-request'
    thread='chat'; project='project'
    message=f'[ARIS_REQ {request_id}]\nsmall transport task'
    controller=Controller.__new__(Controller)
    controller.run_id=run_id
    controller.directory=tmp_path/'runs'/run_id
    controller.directory.mkdir(parents=True)
    controller.config={'supervisor_conversation_id':thread,'supervisor_project_id':project,
                       'text_transport':'app-file-relay'}
    controller.state={'deadline':time.time()+300,'absolute_deadline':time.time()+300}
    phases=[]
    def perform_authorized_operation():
        state_path=controller.directory/'app-relay'/(request_id+'.json')
        state=relay_smoke_test._read_state(state_path)
        command=state['pending_command']
        command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
        relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],
                                             thread,project)
        phases.append(command['operation'])
        receipt_path=command_path.with_suffix('.receipt.json')
        if command['operation']=='SEND':
            receipt_path.write_text('{',encoding='utf-8')
        else:
            snapshot={'thread':{'id':thread,'kind':'chatgpt','projectId':project},
                'turns':[{'id':'fresh-turn','status':'completed','items':[
                    {'type':'userMessage','text':message},
                    {'type':'agentMessage','text':'ARIS_CONTROL_BEGIN\n{}\nARIS_CONTROL_END'}]}]}
            receipt={'operation':'READ','operation_id':command['operation_id'],
                'request_id':request_id,'thread_id':thread,'project_id':project,'snapshot':snapshot}
            relay_smoke_test.atomic_json(receipt_path,receipt)
    controller.check_budget=perform_authorized_operation
    monkeypatch.setattr(research_loop.time,'sleep',lambda _seconds:None)
    response=controller.relay_exchange({'id':request_id,'message':message},
                                       f'[ARIS_REQ {request_id}]')
    saved=relay_smoke_test._read_state(controller.directory/'app-relay'/(request_id+'.json'))
    assert response=='ARIS_CONTROL_BEGIN\n{}\nARIS_CONTROL_END'
    assert phases==['SEND','READ']
    assert saved['send_calls']==1 and saved['phase']=='RESPONSE_RECEIVED'
    assert saved['corrupt_send_receipt'].endswith(':SEND')


def test_relay_recovers_uncertain_send_with_one_shot_read_and_pinned_project(tmp_path):
    request_id='ARIS-VOLHYBRID-20261210-05-OWNER-TIME-EXTENSION-02'
    thread=REQUIRED_SUPERVISOR_CONVERSATION_ID
    project=REQUIRED_SUPERVISOR_PROJECT_ID
    message=f'[ARIS_REQ {request_id}]\nOwner time budget is unlimited.'
    state_path=tmp_path/(request_id+'.json')
    relay_smoke_test.prepare_exchange(state_path,request_id,thread,project,message,
                                      f'[ARIS_REQ {request_id}]',30,0)
    send=relay_smoke_test.issue_command(state_path,'SEND')
    send_path=state_path.with_name(send['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,send_path,send['operation_id'],thread,project)
    stale_deadline=relay_smoke_test._read_state(state_path)
    stale_deadline['deadline']=time.time()-1
    relay_smoke_test.atomic_json(state_path,stale_deadline)

    relay_smoke_test.renew_read_window(state_path,now=time.time())
    read=relay_smoke_test.issue_command(state_path,'READ')
    read_path=state_path.with_name(read['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,read_path,read['operation_id'],thread,project)
    history={'thread':{'id':thread,'kind':'chatgpt'},'turns':[{
        'id':'current-turn','status':'completed','items':[
            {'type':'userMessage','content':[{'type':'text','text':message}]},
            {'type':'agentMessage','text':'ARIS_CONTROL_BEGIN\n{"request_id":"q"}\nARIS_CONTROL_END'}]}]}
    receipt={'operation':'READ','operation_id':read['operation_id'],'request_id':request_id,
        'thread_id':thread,'project_id':project,'snapshot':history}
    result=relay_smoke_test.accept_history(state_path,receipt)
    assert result['phase']=='RESPONSE_RECEIVED'
    assert result['response_turn_id']=='current-turn'
    assert result['response'].startswith('ARIS_CONTROL_BEGIN')
    assert result['send_calls']==1
    assert result['recovery_windows']==1
    assert result['uncertain_send_command']['operation_id']==send['operation_id']


def test_relay_never_uses_missing_project_metadata_for_an_unpinned_thread(tmp_path):
    request_id='project-metadata-missing'
    state_path=tmp_path/'state.json'
    message=f'[ARIS_REQ {request_id}]\nread only'
    relay_smoke_test.prepare_exchange(state_path,request_id,'other-thread','other-project',
                                      message,f'[ARIS_REQ {request_id}]',30,0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    command=relay_smoke_test.issue_command(state_path,'READ')
    command_path=state_path.with_name(command['command_id'].replace(':','-')+'.json')
    relay_smoke_test.authorize_execution(state_path,command_path,command['operation_id'],
                                         'other-thread','other-project')
    receipt={'operation':'READ','operation_id':command['operation_id'],'request_id':request_id,
        'thread_id':'other-thread','project_id':'other-project',
        'snapshot':{'thread':{'id':'other-thread','kind':'chatgpt'},'turns':[]}}
    with pytest.raises(ValueError,match='wrong conversation or Project'):
        relay_smoke_test.accept_history(state_path,receipt)


def test_relay_read_retry_limit_is_five_and_does_not_repeat_send(tmp_path):
    state_path=tmp_path/'bounded-reads.json'
    relay_smoke_test.prepare(state_path,'bounded-reads','chat','project',budget_seconds=300,
                             reserve_seconds=0)
    relay_smoke_test.record(state_path,'SENT_CONFIRMED',pending_command=None,send_calls=1)
    now=time.time()
    for attempt in range(5):
        read=relay_smoke_test.issue_command(state_path,'READ',now=now+attempt*2.1)
        path=state_path.with_name(read['command_id'].replace(':','-')+'.json')
        relay_smoke_test.authorize_execution(state_path,path,read['operation_id'],'chat','project',
                                             now=now+attempt*2.1)
        relay_smoke_test.accept_history(state_path,{'operation':'READ',
            'operation_id':read['operation_id'],'request_id':'bounded-reads','thread_id':'chat',
            'project_id':'project','snapshot':{'thread':{'id':'chat','kind':'chatgpt',
            'projectId':'project'},'turns':[]}},now=now+attempt*2.1)
    with pytest.raises(RuntimeError,match='READ limit'):
        relay_smoke_test.issue_command(state_path,'READ',now=now+11)
    assert relay_smoke_test._read_state(state_path)['send_calls']==1


def test_attachment_review_uses_browser_upload_and_read_relay():
    controller=Controller.__new__(Controller)
    controller.config={'text_transport':'app-file-relay',
        'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
        'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    pending={'id':'req','message':'wire message','attachments':[{'name':'a.csv','bytes':1,
        'sha256':'a'*64,'local_path':'C:/tmp/a.csv'}]}
    controller.state={'pending':pending}
    controller.run_id='ARIS-INFRA-TEST-test'; controller.desktop=None
    calls=[]
    controller.deliver_attachments_via_browser=lambda value:calls.append(('upload_send',value['id']))
    controller.ask_via_relay=lambda value:(calls.append(('text',value['id'])) or ('reply','trace'))
    assert controller.ask('review','body',attachments=['ignored-by-resume'])==('reply','trace')
    assert calls==[('upload_send','req'),('text','req')]
    assert controller.desktop is None


def test_cycle_reserves_final_communication_time_without_extending_absolute_deadline():
    now=10_000
    reserve=final_summary_reserve(180*60)
    state={'started_at_epoch':now,'deadline':now+180*60,'absolute_deadline':now+180*60,
           'science_deadline':now+180*60-reserve,'human_summary_reserve_seconds':reserve}
    status=budget_status(state,now=now)
    assert reserve==20*60
    assert status['remaining_seconds']==180*60
    assert status['science_remaining_seconds']==160*60
    assert status['human_summary_reserve_seconds']==20*60
    assert active_deadline({**state,'phase':'review'})==state['science_deadline']
    assert active_deadline({**state,'phase':'human_summary_pending'})==state['absolute_deadline']


def test_human_summary_is_the_exact_post_request_reply_and_never_becomes_control():
    request_id='research-human-summary'
    answer='Человеческий итог.\n\n'+packet({'request_id':'ignored','action':'task','task':'must not run'})
    text=('You said:\nold question\nChatGPT said:\nold answer\n'
          f'You said:\n[ARIS_HUMAN_SUMMARY {request_id}]\nfinal request\nChatGPT said:\n{answer}')
    assert parse_human_summary(text,request_id)==answer
    assert parse_human_summary(text,'wrong-id') is None
    assert parse_human_summary(text+'\nYou said:\nnew user turn',request_id) is None


def test_stop_runs_one_human_summary_phase_then_stays_terminal(monkeypatch,tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    run_id='ARIS-NEW-RESEARCH-01'; request_id=run_id+'-human-summary'
    answer='Независимый итог для инициатора.'
    transcript=(f'You said:\n[ARIS_HUMAN_SUMMARY {request_id}]\nrequest\n'
                f'ChatGPT said:\n{answer}')
    class Desktop:
        sent=0
        def open(self): return {'url':f'https://chatgpt.com/g/{REQUIRED_SUPERVISOR_PROJECT_ID}-pvgus/c/{REQUIRED_SUPERVISOR_CONVERSATION_ID}','projectId':REQUIRED_SUPERVISOR_PROJECT_ID,'conversationId':REQUIRED_SUPERVISOR_CONVERSATION_ID,'text':transcript,'tree':'','draft':'','generating':False}
        def read(self): return self.open()
        def js(self,*args): self.sent+=1; raise AssertionError('The already delivered final request must not be sent twice')
        def close(self,timeout=5): return None
    class State:
        value={'controller':{'goal':'goal','round':1,'max_rounds':12,'deadline':time.time()+600,
            'absolute_deadline':time.time()+600,'science_deadline':time.time()+300,'phase':'human_summary_pending',
            'completed':2,'reason':'supervisor_stop','completion_mode':'supervisor_stop','science_closed':True,
            'final_summary_request':{'id':request_id,'message':'request','attempted':True,'submitted':True},
            'timing':{'agent_active_seconds':0,'compute_seconds':0,'supervisor_wait_seconds':0,
                      'technical_operations_seconds':0}}}
        def start_run(self,*args,**kwargs): return self.value
        def load_run(self,*args): return self.value
        def _save(self,root,ident,value): self.value=value
    controller=Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID,'infrastructure_ready':True}
    desktop=Desktop()
    controller.rs=State(); controller.wiki=None; controller.desktop=desktop
    controller.worker=lambda: pytest.fail('A stopped scientific cycle must not launch another executor')
    controller.ask=lambda *args: pytest.fail('A final human answer must not re-enter ARIS_CONTROL exchange')
    result=controller.run(run_id)
    assert result['phase']=='human_summary_complete'
    assert (tmp_path/'runs'/run_id/'SUPERVISOR_HUMAN_SUMMARY.md').read_text(encoding='utf-8')==answer
    assert desktop.sent==0 and controller.desktop is None
    resumed=Controller.__new__(Controller)
    resumed.config=controller.config; resumed.rs=controller.rs; resumed.wiki=None; resumed.desktop=None
    resumed.worker=lambda: pytest.fail('A fresh controller must not reopen a terminal run')
    assert resumed.run(run_id)['phase']=='human_summary_complete'


def test_missed_absolute_deadline_records_not_received_without_faking_a_summary(tmp_path):
    controller=Controller.__new__(Controller)
    controller.state={'phase':'human_summary_pending','deadline':time.time()-1,
        'absolute_deadline':time.time()-1,'started_at_epoch':time.time()-10,
        'science_deadline':time.time()-5,'reason':'supervisor_stop'}
    controller.directory=tmp_path
    controller.save=lambda:None
    class Desktop:
        def open(self): pytest.fail('Do not contact the supervisor after the absolute deadline')
    controller.desktop=Desktop()
    assert controller.request_human_summary() is False
    assert controller.state['phase']=='human_summary_unavailable'
    assert not (tmp_path/'SUPERVISOR_HUMAN_SUMMARY.md').exists()
    status=json.loads((tmp_path/'SUPERVISOR_HUMAN_SUMMARY.status.json').read_text(encoding='utf-8'))
    assert status['status']=='NOT_RECEIVED'


def test_active_time_excludes_compute_supervisor_wait_and_technical_work(monkeypatch):
    controller = Controller.__new__(Controller)
    controller.state = {'started_at_epoch':1000,'deadline':1600,'timing':{
        'agent_active_seconds':0,'compute_seconds':2,'supervisor_wait_seconds':3,
        'technical_operations_seconds':1}}
    controller._budget_anchor = 10
    controller._budget_excluded = {'compute_seconds':2,'supervisor_wait_seconds':3,
                                   'technical_operations_seconds':1}
    monkeypatch.setattr(research_loop.time,'monotonic',lambda:20)
    controller._flush_budget()
    assert controller.state['timing']['agent_active_seconds'] == 4


def test_full_browser_copy_without_aria_speakers_is_bound_to_exact_request():
    first=packet({'request_id':'old','action':'task','task':'old'})
    second=packet({'request_id':'new','action':'continue','task':'new'})
    value,raw=parse_copied_reply('Private sidebar titles\n'+first+'\n'+second,'new')
    assert value['task']=='new' and raw==second
    assert parse_copied_reply(first,'new')==(None,None)


def test_artifacts_cannot_escape_worker_directory():
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root/'results.json').write_text('{}')
        assert safe_artifacts(root,['results.json']) == [(root/'results.json').resolve()]
        with pytest.raises(ValueError): safe_artifacts(root,['../secret.txt'])
        with pytest.raises(ValueError): safe_artifacts(root,[str(root.parent/'secret.txt')])


def test_scientific_review_requires_original_package_and_validation_schema(tmp_path):
    for name, body in {
        'experiment.py': 'print("source")', 'config.json': '{}', 'results.json': '{}',
        'report.md': '## Объяснение результатов для инициатора исследования\n\n## Научно-технический отчет',
        'executor-report.json': '{}', 'raw_results.csv': 'x\n1\n',
        'figure.svg': '<svg/>',
        'validation.json': json.dumps([{'property':'identity','expected':1,'actual':1,
            'tolerance':0,'status':'PASS','rationale':'exact identity'}]),
    }.items():
        (tmp_path/name).write_text(body, encoding='utf-8')
    checks, manifest = validate_artifact_package(list(tmp_path.iterdir()))
    assert checks[0]['status'] == 'PASS'
    assert json.loads(manifest.read_text())['experiment.py']['bytes'] > 0
    (tmp_path/'report.md').write_text('report', encoding='utf-8')
    with pytest.raises(ValueError, match='plain-language explanation'):
        validate_artifact_package(list(tmp_path.iterdir()))
    (tmp_path/'report.md').write_text(
        '## Объяснение результатов для инициатора исследования\n\n## Научно-технический отчет',
        encoding='utf-8')
    (tmp_path/'experiment.py').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='empty'):
        validate_artifact_package(list(tmp_path.iterdir()))


def test_large_csv_attachment_is_a_disclosed_edge_excerpt(tmp_path):
    raw = tmp_path/'raw_results.csv'
    raw.write_text('row,value\n'+'\n'.join(f'{i},{i*i}' for i in range(100))+'\n', encoding='utf-8')
    files, limits = prepare_attachments([raw], limit_bytes=1, rows_per_edge=2)
    assert [path.name for path in files] == ['raw_results.attachment-excerpt.csv', 'raw_results.attachment-excerpt.md']
    rows = list(__import__('csv').DictReader(files[0].open(encoding='utf-8')))
    assert [int(row['row']) for row in rows] == [0, 1, 98, 99]
    assert limits[0]['rows'] == 100


def test_only_one_controller_can_mutate_a_run():
    with tempfile.TemporaryDirectory() as name:
        path = Path(name)/'lock'
        with RunLock(path):
            with pytest.raises((OSError, BlockingIOError)):
                with RunLock(path): pass
        with RunLock(path): pass


def test_existing_app_authorization_cannot_approve_other_apps_or_inputs():
    value = {'_meta':{'connector_id':'computer-use','riskLevel':'low','tool_params':{'app':CLASSIC_APP}},
             'requestedSchema':{'properties':{}}}
    assert approved_classic_request(value)
    value['_meta']['tool_params']['app'] = 'another-app'
    assert not approved_classic_request(value)
    value['_meta']['tool_params']['app'] = CLASSIC_APP
    value['requestedSchema']['properties'] = {'password':{'type':'string'}}
    assert not approved_classic_request(value)


def test_ambiguous_dispatch_is_observed_without_resending():
    class Desktop:
        def open(self): return {'url':f'https://chatgpt.com/g/{REQUIRED_SUPERVISOR_PROJECT_ID}-pvgus/c/{REQUIRED_SUPERVISOR_CONVERSATION_ID}','text':'','draft':'','generating':False}
        def js(self,*args): raise AssertionError('Must never resend an ambiguous message')
    controller = Controller.__new__(Controller)
    controller.config = {'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    controller.state = {'pending':{'id':'r','message':'message','attempted':True,'submitted':True}}
    controller.desktop = Desktop()
    with pytest.raises(RuntimeError,match='Ambiguous UI delivery'):
        controller.ask('review','')


def test_stop_and_expired_budget_prevent_any_desktop_operation(monkeypatch, tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    controller = Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    controller.directory = tmp_path/'run'; controller.directory.mkdir()
    controller.state = {'deadline':time.time()+100}
    controller.desktop = None
    stop = controller.directory/'STOP'; stop.write_text('STOP')
    with pytest.raises(InterruptedError): controller.check_budget()
    stop.unlink()
    controller.state['deadline'] = time.time()-1
    with pytest.raises(TimeoutError): controller.check_budget()


def test_terminal_run_resumes_without_launching_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(research_loop,'ROOT',tmp_path)
    controller = Controller.__new__(Controller)
    controller.config={'supervisor_project_id':REQUIRED_SUPERVISOR_PROJECT_ID,
                       'supervisor_conversation_id':REQUIRED_SUPERVISOR_CONVERSATION_ID}
    controller.desktop = None
    class State:
        def load_run(self,*args): raise FileNotFoundError
        def start_run(self,*args,**kwargs):
            return {'controller':{'goal':'g','phase':'stopped','completed':1}}
    controller.rs = State()
    assert controller.run('stopped-run')['completed'] == 1
    assert controller.desktop is None


def _run_managed_lifecycle_fixture(tmp_path, run_id, close_failure):
    script=tmp_path/'synthetic_child.py'
    source='''import sys,time
from pathlib import Path
import json
sys.path.insert(0, __import__('os').getcwd())
from research_loop import Controller, _clock_contract_from_env
run_id,directory,fail=sys.argv[1],Path(sys.argv[2]),sys.argv[3]=='True'
c=Controller.__new__(Controller)
def save():
 data=json.dumps(c.state['result'],sort_keys=True,separators=(',',':')).encode('utf-8')
 (directory/'result.json').write_bytes(data)
c.save=save
class Desktop:
 def close(self,timeout=5):
  if fail: raise OSError('injected close failure')
c.desktop=Desktop()
s={'phase':'human_summary_complete','absolute_deadline':float(__import__('os').environ['ARIS_PARENT_EPOCH_DEADLINE']),
   'clock_contract':_clock_contract_from_env(),
   'result':{'raw_metrics':'{"synthetic": 1}'},'report':'synthetic/report.md'}
def body(ident,*args):
 c.run_id=ident; c.directory=directory; c.state=s; c._run_started=True; return s
c._run=body; c.run(run_id)
try: c.worker()
except RuntimeError: pass
else: raise AssertionError('worker started after finalization')
'''
    script.write_text(source,encoding='utf-8')
    return run_managed_child([sys.executable,str(script),run_id,str(tmp_path),str(close_failure)],
                             run_id,tmp_path,time.time()+20,cwd=Path(__file__).parent)


def test_lifecycle_publishes_success_only_after_resource_close(tmp_path):
    watchdog=_run_managed_lifecycle_fixture(tmp_path,'synthetic-normal',False)
    lifecycle=json.loads((tmp_path/'lifecycle_terminal.json').read_text(encoding='utf-8'))
    result=(tmp_path/'result.json').read_bytes()
    expected=b'{"raw_metrics":"{\\"synthetic\\": 1}"}'
    assert watchdog['status']=='NORMAL_OBSERVED'
    assert watchdog['child_exit_code']==0 and watchdog['lifecycle_receipt_valid'] is True
    assert lifecycle['status']=='PASS' and lifecycle['result_preserved'] is True
    assert lifecycle['task_execution_status']=='COMPLETED' and lifecycle['continuation_eligible'] is False
    assert json.loads(result)=={'raw_metrics':'{"synthetic": 1}'}
    assert hashlib.sha256(result).digest()==hashlib.sha256(expected).digest()
    assert (tmp_path/'watchdog_terminal.json').is_file()


def test_lifecycle_finalizer_failure_preserves_result_and_blocks_workers(tmp_path):
    watchdog=_run_managed_lifecycle_fixture(tmp_path,'synthetic-finalizer-failure',True)
    lifecycle=json.loads((tmp_path/'lifecycle_terminal.json').read_text(encoding='utf-8'))
    result=(tmp_path/'result.json').read_bytes()
    expected=b'{"raw_metrics":"{\\"synthetic\\": 1}"}'
    assert watchdog['status']=='CHILD_EXIT_OR_LIFECYCLE_VALIDATION_FAIL'
    assert watchdog['child_exit_code']==0 and watchdog['lifecycle_receipt_valid'] is False
    assert lifecycle['phase']=='technical_fix_required' and lifecycle['status']=='FAIL'
    assert lifecycle['error']=='injected close failure' and lifecycle['result_preserved'] is True
    assert lifecycle['task_execution_status']=='FAILED' and lifecycle['continuation_eligible'] is False
    assert json.loads(result)=={'raw_metrics':'{"synthetic": 1}'}
    assert hashlib.sha256(result).digest()==hashlib.sha256(expected).digest()
    assert json.loads((tmp_path/'watchdog_terminal.json').read_text(encoding='utf-8'))['lifecycle_status']=='FAIL'


def test_lifecycle_receipt_rejects_out_of_order_or_inconsistent_fields():
    from research_loop import _valid_managed_lifecycle
    invocation={'invocation_id':'i1','start_qpc_ns':100,'cutoff_qpc_ns':120,'deadline_qpc_ns':130,
                'start_epoch':10.0,'deadline_epoch':13.0}
    good={'run_id':'r1','status':'PASS','task_execution_status':'COMPLETED','task_success':True,
          'continuation_eligible':False,'finalized_at_epoch':12.0,'finalized_at_qpc_ns':110,
          'invocation_id':'i1','start_qpc_ns':100,'cutoff_qpc_ns':120,'deadline_qpc_ns':130,
          'start_epoch':10.0,'deadline_epoch':13.0}
    assert _valid_managed_lifecycle(good,'r1',10.5,105,13.0,invocation)
    for key,value in [('finalized_at_epoch',9.0),('finalized_at_qpc_ns',99),('deadline_epoch',12.0),
                      ('deadline_qpc_ns',129),('task_success',False),('task_execution_status','FAILED')]:
        candidate=dict(good); candidate[key]=value
        assert not _valid_managed_lifecycle(candidate,'r1',10.5,105,13.0,invocation), key
    assert not _valid_managed_lifecycle(good,'other',10.5,105,13.0,invocation)
    assert not _valid_managed_lifecycle(good,'r1',10.5,105,14.0,invocation)


@pytest.mark.parametrize('field,value', [
    ('finalized_at_epoch', float('nan')),
    ('finalized_at_epoch', float('inf')),
    ('phase', 'budget_exhausted'),
    ('phase', 'technical_fix_required'),
    ('error', 'close failed'),
])
def test_lifecycle_receipt_rejects_nonfinite_or_contradictory_success(field,value):
    from research_loop import _valid_managed_lifecycle
    invocation={'invocation_id':'i1','start_qpc_ns':100,'cutoff_qpc_ns':120,'deadline_qpc_ns':130,
                'start_epoch':10.0,'deadline_epoch':13.0}
    good={'run_id':'r1','status':'PASS','phase':'complete','error':None,
          'task_execution_status':'COMPLETED','task_success':True,'continuation_eligible':False,
          'finalized_at_epoch':12.0,'finalized_at_qpc_ns':110,**invocation}
    good[field]=value
    assert not _valid_managed_lifecycle(good,'r1',10.5,105,13.0,invocation)


def test_expired_clock_contract_rejects_before_popen(tmp_path,monkeypatch):
    now_qpc=time.perf_counter_ns(); now_epoch=time.time(); calls=[]
    contract={'invocation_id':'expired','start_qpc_ns':now_qpc-2_000_000_000,
        'cutoff_qpc_ns':now_qpc-1_500_000_000,'deadline_qpc_ns':now_qpc-1_000_000_000,
        'start_epoch':now_epoch-2.0,'deadline_epoch':now_epoch-1.0,'clock_source':'MONOTONIC_PERF_COUNTER'}
    monkeypatch.setattr(research_loop.subprocess,'Popen',lambda *a,**k:calls.append((a,k)))
    receipt=run_managed_child(['must-not-launch'],'expired-run',tmp_path,contract['deadline_epoch'],
                              cwd=tmp_path,clock_contract=contract)
    assert calls==[]
    assert receipt['status']=='HARD_DEADLINE_BEFORE_START'
    assert receipt['child_pid'] is None


def test_delayed_launch_uses_remaining_time_and_original_contract(tmp_path,monkeypatch):
    from research_loop import _make_clock_contract
    now_qpc=time.perf_counter_ns(); now_epoch=time.time()
    contract={'invocation_id':'delayed','start_qpc_ns':now_qpc-1_000_000_000,
        'cutoff_qpc_ns':now_qpc+3_000_000_000,'deadline_qpc_ns':now_qpc+4_000_000_000,
        'start_epoch':now_epoch-1.0,'deadline_epoch':now_epoch+4.0,'clock_source':'MONOTONIC_PERF_COUNTER'}
    observed={}
    class FakeProcess:
        pid=123
        returncode=0
        def wait(self,timeout=None):
            observed['wait_timeout']=timeout
            return 0
    def fake_popen(argv,**kwargs):
        observed.update(kwargs['env'])
        receipt={'schema_version':2,'run_id':'delayed-run','status':'PASS','phase':'complete','error':None,
            'task_execution_status':'COMPLETED','task_success':True,'continuation_eligible':False,
            'finalized_at_epoch':time.time(),'finalized_at_qpc_ns':time.perf_counter_ns(),
            'invocation_id':contract['invocation_id'],'start_qpc_ns':contract['start_qpc_ns'],
            'cutoff_qpc_ns':contract['cutoff_qpc_ns'],'deadline_qpc_ns':contract['deadline_qpc_ns'],
            'start_epoch':contract['start_epoch'],'deadline_epoch':contract['deadline_epoch']}
        (tmp_path/'lifecycle_terminal.json').write_text(json.dumps(receipt),encoding='utf-8')
        marker={'run_id':'delayed-run','invocation_id':contract['invocation_id'],'status':'CLOSED',
            'task_execution_status':'COMPLETED','finalized_at_qpc_ns':receipt['finalized_at_qpc_ns'],
            'deadline_qpc_ns':contract['deadline_qpc_ns'],'terminal_hash':research_loop._receipt_hash(receipt)}
        (tmp_path/'terminal_execution.json').write_text(json.dumps(marker),encoding='utf-8')
        return FakeProcess()
    monkeypatch.setattr(research_loop.subprocess,'Popen',fake_popen)
    monkeypatch.setattr(research_loop,'_windows_job',lambda *args:(None,None))
    result=run_managed_child(['synthetic'],'delayed-run',tmp_path,contract['deadline_epoch'],
                             cwd=tmp_path,clock_contract=contract)
    assert result['status']=='NORMAL_OBSERVED'
    assert observed['ARIS_INVOCATION_ID']=='delayed'
    assert observed['ARIS_PARENT_QPC_DEADLINE_NS']==str(contract['deadline_qpc_ns'])
    assert 0 < observed['wait_timeout'] < 4.1


@pytest.mark.parametrize('marker_mode,expected', [
    ('missing','CHILD_EXIT_OR_LIFECYCLE_VALIDATION_FAIL'),
    ('mismatch','CHILD_EXIT_OR_LIFECYCLE_VALIDATION_FAIL'),
    ('valid','NORMAL_OBSERVED'),
])
def test_managed_child_requires_matching_terminal_pair(tmp_path,monkeypatch,marker_mode,expected):
    from research_loop import _make_clock_contract
    contract=_make_clock_contract(time.time()+5,0)
    class FakeProcess:
        pid=123
        returncode=0
        def wait(self,timeout=None): return 0
    def fake_popen(argv,**kwargs):
        lifecycle={'schema_version':2,'run_id':'pair-run','status':'PASS','phase':'complete','error':None,
            'task_execution_status':'COMPLETED','task_success':True,'continuation_eligible':False,
            'finalized_at_epoch':time.time(),'finalized_at_qpc_ns':time.perf_counter_ns(),
            'invocation_id':contract['invocation_id'],'start_qpc_ns':contract['start_qpc_ns'],
            'cutoff_qpc_ns':contract['cutoff_qpc_ns'],'deadline_qpc_ns':contract['deadline_qpc_ns'],
            'start_epoch':contract['start_epoch'],'deadline_epoch':contract['deadline_epoch']}
        (tmp_path/'lifecycle_terminal.json').write_text(json.dumps(lifecycle),encoding='utf-8')
        if marker_mode!='missing':
            terminal={'run_id':'pair-run','invocation_id':contract['invocation_id'],'status':'CLOSED',
                'task_execution_status':'COMPLETED','finalized_at_qpc_ns':lifecycle['finalized_at_qpc_ns'],
                'deadline_qpc_ns':contract['deadline_qpc_ns'],'terminal_hash':research_loop._receipt_hash(lifecycle)}
            if marker_mode=='mismatch': terminal['terminal_hash']='bad-hash'
            (tmp_path/'terminal_execution.json').write_text(json.dumps(terminal),encoding='utf-8')
        return FakeProcess()
    monkeypatch.setattr(research_loop.subprocess,'Popen',fake_popen)
    monkeypatch.setattr(research_loop,'_windows_job',lambda *args:(None,None))
    receipt=run_managed_child(['synthetic'],'pair-run',tmp_path,contract['deadline_epoch'],
                              cwd=tmp_path,clock_contract=contract)
    assert receipt['status']==expected
    assert receipt['terminal_pair_valid'] is (marker_mode=='valid')


def test_lifecycle_finalization_is_idempotent_and_preserves_receipt_pair(tmp_path):
    controller=Controller.__new__(Controller)
    controller.run_id='idempotent-run'; controller.directory=tmp_path; controller.desktop=None
    from research_loop import _make_clock_contract
    deadline=time.time()+20
    clock=_make_clock_contract(deadline,0)
    controller.state={'phase':'human_summary_complete','absolute_deadline':deadline,
        'clock_contract':clock,'result':{'raw_metrics':'{"synthetic": 2}'},'report':'synthetic/report.md'}
    saves=[]
    def save():
        saves.append(dict(controller.state))
        (tmp_path/'saved-state.json').write_text(json.dumps(controller.state,sort_keys=True),encoding='utf-8')
    controller.save=save
    first=controller.finalize_lifecycle()
    before=[(tmp_path/name).read_bytes() for name in ('lifecycle_terminal.json','terminal_execution.json')]
    second=controller.finalize_lifecycle()
    after=[(tmp_path/name).read_bytes() for name in ('lifecycle_terminal.json','terminal_execution.json')]
    assert first==second and before==after and len(saves)==1
    assert json.loads(after[1])['terminal_hash']==research_loop._receipt_hash(first)
    corrupt=dict(first,status='FAIL')
    (tmp_path/'lifecycle_terminal.json').write_text(json.dumps(corrupt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    corrupt_bytes=(tmp_path/'lifecycle_terminal.json').read_bytes()
    with pytest.raises(RuntimeError,match='Terminal marker and immutable lifecycle receipt disagree'):
        controller.finalize_lifecycle()
    assert (tmp_path/'lifecycle_terminal.json').read_bytes()==corrupt_bytes
    assert (tmp_path/'terminal_execution.json').read_bytes()==after[1]


def test_deadline_during_physical_state_save_cannot_leave_task_success(tmp_path):
    controller=Controller.__new__(Controller)
    controller.run_id='save-deadline-run'; controller.directory=tmp_path; controller.desktop=None
    from research_loop import _make_clock_contract
    deadline=time.time()+0.12
    clock=_make_clock_contract(deadline,0)
    controller.state={'phase':'human_summary_complete','absolute_deadline':deadline,
        'clock_contract':clock,'result':{'raw_metrics':'{"synthetic": 3}'},'report':'synthetic/report.md'}
    calls=[]
    def save():
        calls.append(1)
        if len(calls)==1: time.sleep(.18)
        (tmp_path/'saved-state.json').write_text(json.dumps(controller.state,sort_keys=True),encoding='utf-8')
    controller.save=save
    receipt=controller.finalize_lifecycle()
    saved=json.loads((tmp_path/'saved-state.json').read_text(encoding='utf-8'))
    assert receipt['status']=='FAIL'
    assert receipt['task_execution_status']=='FAILED' and receipt['task_success'] is False
    assert saved['task_execution_status']=='FAILED' and saved['task_success'] is False
    assert receipt['finalized_at_qpc_ns']>clock['deadline_qpc_ns']


@pytest.mark.skipif(os.name!='nt',reason='Windows Job Object integration is platform-specific')
def test_windows_job_kills_parent_and_live_descendant_tree(tmp_path):
    ready=tmp_path/'pids.json'
    child_script=tmp_path/'tree_child.py'
    child_script.write_text('''import json,subprocess,sys,time
from pathlib import Path
ready=Path(sys.argv[1])
desc=subprocess.Popen([sys.executable,'-c',"import time; time.sleep(120)"])
ready.write_text(json.dumps({'parent':__import__('os').getpid(),'descendant':desc.pid}),encoding='utf-8')
time.sleep(120)
''',encoding='utf-8')
    receipt=run_managed_child([sys.executable,str(child_script),str(ready)],'windows-tree-run',tmp_path,time.time()+3,
                              cwd=Path(__file__).parent,finalization_reserve_seconds=.5)
    pids=json.loads(ready.read_text(encoding='utf-8'))
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    for pid in (pids['parent'],pids['descendant']):
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            assert ctypes.get_last_error()==87, f'could not verify PID {pid}'
            continue
        code=ctypes.c_ulong()
        try:
            assert kernel.GetExitCodeProcess(handle,ctypes.byref(code))
            assert code.value!=259, f'process {pid} still active'
        finally: kernel.CloseHandle(handle)
    assert receipt['status']=='HARD_DEADLINE_TERMINATED'
    assert receipt['job_object_assigned'] is True
    assert receipt['descendant_tree_terminated'] is True
    assert receipt['job_active_processes_after_termination']==0


def test_status_is_printable_in_windows_legacy_console(monkeypatch, tmp_path, capsys):
    (tmp_path/'local.json').write_text('{}', encoding='utf-8')
    class State:
        def load_run(self, *args): return {'controller': {'review': '\ue200'}}
    class FakeController:
        def __init__(self, config): self.rs = State()
    monkeypatch.setattr(research_loop, 'ROOT', tmp_path)
    monkeypatch.setattr(research_loop, 'Controller', FakeController)
    monkeypatch.setattr('sys.argv', ['research_loop.py', 'status', 'run-1'])
    research_loop.main()
    output = capsys.readouterr().out
    assert output.isascii()
    assert json.loads(output) == {'review': '\ue200'}


def test_timestamp_contract_normalizes_seconds_microseconds_and_nanoseconds():
    ns = aris_science.normalize_timestamp_ns
    assert ns('2026-01-02T03:04:05.123456789Z') == 1767323045_123456789
    assert ns('2026-01-02T04:04:05.123456789+01:00') == ns('2026-01-02T03:04:05.123456789Z')
    assert ns(1767323045123456, 'us') == ns(1767323045123456789, 'ns') // 1000 * 1000
    with pytest.raises(ValueError, match='explicit UTC offset'):
        ns('2026-01-02T03:04:05')
    with pytest.raises(ValueError, match='require unit'):
        ns(1767323045)
    assert ns('1969-12-31T23:59:59.500000Z') == -500_000_000
    assert ns(datetime(1969, 12, 31, 15, 59, 59, 500000,
                       tzinfo=timezone(timedelta(hours=-8)))) == -500_000_000
    with pytest.raises(ValueError, match='Invalid numeric timestamp'):
        ns(float('nan'), 's')


def test_time_series_contract_rejects_duplicate_and_noncausal_rows():
    contract = {'observation_id': 'id', 'timestamps': {
        'available': 'ms', 'origin': 'ms', 'target_end': 'ms'},
        'availability_order': [('available', 'origin'), ('origin', 'target_end')],
        'expected_rows': 1}
    row = {'id': 'a', 'available': 10, 'origin': 10, 'target_end': 20}
    assert aris_science.validate_time_series([row], contract)['status'] == 'PASS'
    with pytest.raises(ValueError, match='duplicate observation key'):
        aris_science.validate_time_series([row, row], {**contract, 'expected_rows': 2})
    with pytest.raises(ValueError, match='Causal timestamp order'):
        aris_science.validate_time_series([{**row, 'available': 11}], contract)


def test_keyed_join_preflight_catches_timestamp_dtype_and_coverage_mismatches():
    left = [{'t': '2026-01-02T03:04:05.123456Z', 'asset': 'BTC', 'prediction': 1.0}]
    right = [{'t': 1767323045123456, 'asset': 'BTC', 'actual': 0.9}]
    assert aris_science.validate_keyed_join(
        left, right, ['t', 'asset'], timestamp_units={'t': 'us'})['joined_rows'] == 1
    with pytest.raises(ValueError, match='Join coverage differs'):
        aris_science.validate_keyed_join(left, [{**right[0], 't': right[0]['t'] + 1}],
                                         ['t', 'asset'], timestamp_units={'t': 'us'})
    with pytest.raises(ValueError, match='not unique'):
        aris_science.validate_keyed_join(left * 2, right, ['t', 'asset'], timestamp_units={'t': 'us'})


def test_task_state_and_stage_checkpoints_are_atomic_and_immutable(tmp_path):
    record = {'state_history': [], 'stage_checkpoints': {}}
    aris_science.advance_task(record, 'ASSIGNED')
    aris_science.advance_task(record, 'PREPARING')
    aris_science.advance_task(record, 'COMPUTING', compute_delta=2.5)
    assert aris_science.advance_task(record, 'COMPUTED')['compute_accounting_seconds'] == 2.5
    output = tmp_path / 'predictions.csv'
    output.write_text('x\n1\n', encoding='utf-8')
    checkpoint = tmp_path / 'scientific_stages.json'
    aris_science.checkpoint_stage(checkpoint, 'prediction', 'COMPLETE', [output])
    saved = json.loads(checkpoint.read_text(encoding='utf-8'))
    assert saved['stages']['prediction']['outputs'][0]['sha256'] == aris_science.sha256_file(output)
    with pytest.raises(ValueError, match='immutable'):
        aris_science.checkpoint_stage(checkpoint, 'prediction', 'COMPLETE', [])
    with pytest.raises(ValueError, match='Invalid ARIS task transition'):
        aris_science.advance_task(record, 'ASSIGNED')


def test_worker_resume_requires_intact_completed_stage_outputs(tmp_path):
    output = tmp_path / 'predictions.csv'
    output.write_text('id,prediction\na,1\n', encoding='utf-8')
    path = tmp_path / 'scientific_stages.json'
    aris_science.checkpoint_stage(path, 'prediction', 'COMPLETE', [output])
    assert aris_science.has_durable_workflow_checkpoint(path)
    output.write_text('id,prediction\na,999\n', encoding='utf-8')
    assert not aris_science.has_durable_workflow_checkpoint(path)
    assert not aris_science.has_durable_workflow_checkpoint(tmp_path / 'missing.json')


def test_review_levels_require_separate_evidence_and_never_promote_from_receipt_alone(tmp_path):
    assert aris_science.review_level({}) == 'R0_TEXT_ONLY'
    receipt = {'delivery_receipt': {'delivered': True, 'content_observations': [{'rows': 4}]}}
    assert aris_science.review_level(receipt) == 'R1_ARTIFACTS_RECEIVED'
    assert aris_science.review_level({**receipt, 'numeric_reproduction': {'executed': True}}) == 'R1_ARTIFACTS_RECEIVED'
    proof_path = tmp_path / 'numeric-proof.json'
    proof_path.write_text(json.dumps({'command': 'check.py', 'exit_code': 0, 'computed_result': 3}), encoding='utf-8')
    numeric = {'executed': True, 'exit_code': 0, 'tool': 'python', 'command': 'check.py',
               'computed_result': 3, 'evidence_path': str(proof_path),
               'evidence_sha256': aris_science.sha256_file(proof_path)}
    assert aris_science.review_level({**receipt, 'numeric_reproduction': numeric}) == 'R2_NUMERICALLY_REPRODUCED'
    fake = {**numeric, 'evidence_sha256': 'abc'}
    assert aris_science.review_level({**receipt, 'numeric_reproduction': fake}) == 'R1_ARTIFACTS_RECEIVED'


def test_review_bundle_registry_preserves_hashes_and_discloses_missing_metadata(tmp_path):
    run_root = tmp_path / 'run'
    source = run_root / 'iteration-1'
    source.mkdir(parents=True)
    data = {
        'experiment.py': 'assert 1 + 1 == 2\n',
        'config.json': '{"seed": 7}', 'results.json': '{"metric": 2}',
        'validation.json': '[]', 'report.md': '## Объяснение результатов для инициатора исследования\nПроверено.\n## Научно-технический отчет\nОграничения.\n',
        'primary_results.csv': 'id,prediction\na,2\n',
    }
    for name, value in data.items():
        (source / name).write_text(value, encoding='utf-8')
    bundle = aris_science.create_review_bundle(source, source / 'review_bundle',
        research_id='R-1', iteration=1, question='Q?', hypothesis='H?', result={'metric': 2},
        compute_accounting={'cpu_time_seconds': None})
    assert (bundle / 'preregistration.json').exists()
    assert (bundle / 'primary_results.csv').read_text() == data['primary_results.csv']
    manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    assert aris_science.sha256_file(bundle / 'primary_results.csv') == manifest['files']['primary_results.csv']['sha256']
    registry = run_root / 'artifact_registry.json'
    record = aris_science.register_bundle(registry, bundle, research_id='R-1', task_id='T-1', iteration=1)
    assert record['review_level'] == 'R0_TEXT_ONLY'
    assert json.loads(registry.read_text(encoding='utf-8'))[0]['manifest_sha256'] == aris_science.sha256_file(bundle / 'manifest.json')
    moved = tmp_path / 'moved-run'
    run_root.rename(moved)
    moved_registry = moved / 'artifact_registry.json'
    relocated = aris_science.resolve_registered_bundle(moved_registry,
        json.loads(moved_registry.read_text(encoding='utf-8'))[0])
    assert relocated == moved / 'iteration-1' / 'review_bundle'
    (relocated / 'primary_results.csv').write_text('tampered\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Registered artifact is missing or changed'):
        aris_science.resolve_registered_bundle(moved_registry,
            json.loads(moved_registry.read_text(encoding='utf-8'))[0])
    with pytest.raises(ValueError, match='changed artifact'):
        aris_science.register_bundle(moved_registry, relocated, research_id='R-1', task_id='T-1', iteration=1)
