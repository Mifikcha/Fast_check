"""Two persistent Codex roles, deterministic file/SQLite protocol, no UI transport."""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
import uuid
import jsonschema
from filelock import FileLock
from engine import ROOT, sha, write_json

ROLES={'SUPERVISOR_PLAN':'Supervisor','EXECUTOR_PREPARE':'Executor',
       'LITERATURE_EXTRACTION':'Supervisor','EXECUTOR_VALIDATE':'Executor','SUPERVISOR_REVIEW':'Supervisor',
       'LITERATURE_STANDARD':'Executor','LITERATURE_DEEP':'Supervisor',
       'BATCH_REVIEW':'Supervisor','KNOWLEDGE_SYNTHESIS':'Supervisor'}
TERMINAL={'COMPLETE','FAILED','INTERRUPTED_BUDGET','STOPPED','HOLD_RESOURCE'}
DECISIONS=('ACCEPT','REVISE','CONTINUE','STOP','HOLD','READY')
LEVELS={
 'SCREENING':'Deterministic local semantic relevance screening; do not invoke an AI agent.',
 'STANDARD':'Extract decisive ideas, models, empirical numbers, limitations and page-backed evidence; keep the card compact.',
 'DEEP':'Inspect mathematical and methodological details: variables, units, assumptions, model equations, identification, uncertainty, replication requirements and contradictions. Separate author results from interpretations; never invent inaccessible mathematics.'}


def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


class Orchestrator:
    def __init__(self,workspace=None,config_path=None):
        self.cfg=json.loads(Path(config_path or ROOT/'agents.json').read_text(encoding='utf-8'))
        if set(self.cfg['agents'])!={'Executor','Supervisor'}: raise ValueError('Exactly two agents required')
        if self.cfg['sandbox']!='read-only' or not 0<self.cfg['task_seconds']<=600: raise ValueError('Unsafe runtime configuration')
        for role in self.cfg['agents'].values():
            if role['reasoning_effort'] in ('ultra','persistent'): raise ValueError('Delegating/unbounded effort is not allowed')
        self.root=Path(workspace or ROOT/self.cfg['workspace']).resolve()
        for folder in ('tasks','requests','responses','artifacts','literature','experiments','logs','checkpoints','state'):
            (self.root/folder).mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.root/'state/tasks.sqlite',timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.executescript('''PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,body TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS sessions(role TEXT PRIMARY KEY,thread_id TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,task_id TEXT,role TEXT,model TEXT,effort TEXT,
            started REAL,elapsed REAL,status TEXT,input_tokens INTEGER,output_tokens INTEGER,cached_tokens INTEGER);''')
        if 'model_started' not in [r[1] for r in self.db.execute('PRAGMA table_info(calls)')]:
            self.db.execute('ALTER TABLE calls ADD COLUMN model_started INTEGER NOT NULL DEFAULT 0')
            self.db.execute('UPDATE calls SET model_started=1 WHERE input_tokens IS NOT NULL');self.db.commit()

    def owner(self):
        path=self.root/'state/owner.json'
        if not path.exists(): raise PermissionError('Owner authorization has not been configured')
        return json.loads(path.read_text(encoding='utf-8'))

    def save(self,task):
        with self.db:self.db.execute('INSERT OR REPLACE INTO tasks VALUES(?,?)',(task['task_id'],json.dumps(task)))
        write_json(self.root/'tasks'/(task['task_id']+'.json'),task)

    def task(self,ident):
        row=self.db.execute('SELECT body FROM tasks WHERE id=?',(ident,)).fetchone()
        if not row: raise ValueError('Unknown task')
        return json.loads(row[0])

    def enqueue(self,kind,instruction,inputs,result_schema,parent=None,mode='STANDARD',ident=None,seconds=None):
        if kind not in ROLES or mode not in ('SCREENING','STANDARD','DEEP'): raise ValueError('Unsupported task')
        ident=ident or 'LE03-'+uuid.uuid4().hex[:16]
        if self.db.execute('SELECT 1 FROM tasks WHERE id=?',(ident,)).fetchone(): return self.task(ident)
        artifacts=[]
        for name in inputs:
            path=Path(name).resolve()
            if not path.is_file(): raise ValueError('Missing input artifact: '+str(path))
            artifacts.append({'path':str(path),'sha256':sha(path)})
        request=self.root/'requests'/(ident+'.input.json')
        write_json(request,{'task_id':ident,'task_type':kind,'assigned_agent':ROLES[kind],
                            'analysis_level':mode,'analysis_instructions':LEVELS[mode],'instruction':instruction,'input_artifacts':artifacts})
        schema=obj({'task_id':{'type':'string','const':ident},'input_sha256':{'type':'string','const':sha(request)},
                    'decision':{'type':'string','enum':list(DECISIONS)},'summary':{'type':'string'},'result':result_schema})
        schema_file=self.root/'requests'/(ident+'.schema.json');write_json(schema_file,schema)
        budget=min(seconds if seconds is not None else self.cfg['task_seconds'],self.cfg['task_seconds'])
        if budget<=0: raise ValueError('Invalid task budget')
        task={'task_id':ident,'parent_task_id':parent,'task_type':kind,'assigned_agent':ROLES[kind],
              'input_artifacts':artifacts,'output_artifacts':[],'status':'PENDING','created_at':time.time(),
              'deadline':time.time()+budget,'resource_budget':{'wall_seconds':budget,'max_launches':2},
              'acceptance_criteria':['exact task_id and input SHA-256','completed native Codex turn',
                                     'schema validation','owner authorization remains active'],
              'request':str(request),'input_sha256':sha(request),'schema':str(schema_file),'launches':0,'mode':mode}
        self.save(task);return task

    def guard(self,task,model=True):
        policy=self.owner()
        if policy.get('status')!='RUN': raise PermissionError('Owner authorization is not RUN')
        if policy.get('scope')!='literature_pilot' or task['task_type'] not in policy.get('allowed_task_types',[]):
            raise PermissionError('Task outside owner authorization')
        if policy.get('allow_financial_backtests') is not False: raise PermissionError('Invalid financial permission boundary')
        if time.time()>=task['deadline']: raise TimeoutError('Original task deadline exhausted; no reset')
        if task['launches']>=task['resource_budget']['max_launches']: raise TimeoutError('Per-task launch limit')
        used=self.db.execute('SELECT coalesce(sum(model_started),0),coalesce(sum(input_tokens+output_tokens),0) FROM calls').fetchone()
        if model and (used[0]>=self.cfg['max_calls'] or used[1]>=self.cfg['max_total_tokens']): raise TimeoutError('Global pilot resource budget exhausted')
        if model and self.db.execute('SELECT count(*) FROM calls WHERE model_started=1 AND (input_tokens IS NULL OR output_tokens IS NULL)').fetchone()[0]:
            raise PermissionError('Native usage is unreconciled; no additional model call is authorized by the token cap')
        for artifact in task['input_artifacts']:
            if sha(artifact['path'])!=artifact['sha256']: raise ValueError('Input artifact modified')
        if sha(task['request'])!=task['input_sha256']: raise ValueError('Request modified')

    def command(self,task,output):
        role=task['assigned_agent'];settings=self.cfg['agents'][role]
        exe=shutil.which('codex.exe') or shutil.which('codex')
        if not exe: raise FileNotFoundError('Codex CLI is not installed')
        args=[exe,'--no-daemon','-a','never','-s','read-only','-C',str(self.root),
              '-c','forced_login_method="chatgpt"','-c','model_provider="openai"',
              '-c','service_tier="default"','-c','hide_agent_reasoning=true',
              '-c','model_reasoning_effort='+json.dumps(settings['reasoning_effort']),
              '--disable','multi_agent','--disable','multi_agent_v2','--disable','apps']
        # Scientific workers need only local shell/file tools; existing MCP services stay unchanged.
        config=Path.home()/'.codex/config.toml'
        if config.exists():
            for name in tomllib.loads(config.read_text(encoding='utf-8')).get('mcp_servers',{}):
                if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('Unsupported MCP config key')
                args+=['-c',f'mcp_servers.{name}.enabled=false']
        row=self.db.execute('SELECT thread_id FROM sessions WHERE role=?',(role,)).fetchone()
        args+=['exec']
        if row: args+=['resume',row[0]]
        args+=['--model',settings['model'],'--json','--output-schema',task['schema'],'-o',str(output),'-']
        return args

    def run(self,ident):
        with FileLock(self.root/'state/orchestrator.lock',timeout=1):
            task=self.task(ident)
            if task['status']=='COMPLETE':
                self.guard_after(task)
                for artifact in task['output_artifacts']:
                    if sha(artifact['path'])!=artifact['sha256']:raise ValueError('Completed response modified')
                return json.loads(Path(task['response']).read_text(encoding='utf-8'))
            if task['status'] in TERMINAL: raise RuntimeError('Terminal task: '+task['status'])
            if task['mode']=='SCREENING':raise PermissionError('SCREENING is deterministic; use pilot_le03.py screen')
            try:self.guard(task)
            except TimeoutError:
                task['status']='INTERRUPTED_BUDGET';self.save(task);raise
            role=task['assigned_agent'];call_id=task['task_id']+'-'+str(task['launches']+1)
            output=self.root/'responses'/(call_id+'.raw.json');events=self.root/'logs'/(call_id+'.jsonl')
            instructions=(self.root/'requests'/(role+'.md')).read_text(encoding='utf-8')
            if self.cfg.get('session_policy')=='task':instructions='' # Role policy already lives in developer instructions.
            prompt=(instructions+'\nRead this task request: '+task['request']+
                    '\nEcho task_id '+ident+' and input_sha256 '+task['input_sha256']+
                    '. Return only the schema-conforming final response. Never use ChatGPT UI or delegate. '+
                    'No financial backtests. Preserve owner STOP/HOLD. Read only the artifacts required by this stage. '+
                    'Use deterministic inspection/validation tools instead of reading long scientific texts for routine checks. '+
                    'Batch independent reads into one tool round where supported. Do not reread already loaded context or unrelated vault contents.')
            if self.cfg.get('inline_science'):
                prompt='Task request (exact verified file contents):\n'+Path(task['request']).read_text(encoding='utf-8')+'\nEcho task_id '+ident+' and input_sha256 '+task['input_sha256']+'. Return only the schema-conforming response. Scientific source packets follow inline; read them in full without redundant file calls. Original PDF/Markdown/image tools remain available for genuine ambiguities.'
            if task.get('recovery_note'):prompt+='\nRECOVERY GUIDANCE: '+task['recovery_note']
            prompt_file=self.root/'requests'/(call_id+'.prompt.txt');prompt_file.write_text(prompt,encoding='utf-8')
            task['last_prompt']={'path':str(prompt_file),'sha256':sha(prompt_file)}
            task.update(status='RUNNING',launches=task['launches']+1,last_started_at=time.time());self.save(task)
            settings=self.cfg['agents'][role]
            with self.db:self.db.execute('INSERT INTO calls(id,task_id,role,model,effort,started,elapsed,status,input_tokens,output_tokens,cached_tokens) VALUES(?,?,?,?,?,?,0,?,NULL,NULL,NULL)',
                (call_id,ident,role,settings['model'],settings['reasoning_effort'],time.time(),'STARTING'))
            env=dict(os.environ,OPENAI_API_KEY='',CODEX_API_KEY='',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
            for key in ('OPENAI_BASE_URL','OPENAI_ORG_ID'):env.pop(key,None)
            stderr=self.root/'logs'/(call_id+'.stderr.log');q=queue.Queue();process=job=kernel=None
            started=time.monotonic();usage={};completed=False;failure=None
            sys.path.insert(0,str(ROOT.parent/'aris_desktop'))
            from research_loop import _windows_job,terminate_process_tree
            try:
                if self.cfg.get('backend')=='app_server':
                    from codex_files import run_turn
                    response,usage=run_turn(self,task,prompt,output,events,stderr)
                    self.guard_after(task)
                    jsonschema.validate(response,json.loads(Path(task['schema']).read_text(encoding='utf-8')))
                    task.update(status='COMPLETE',response=str(output),completed_at=time.time(),
                                output_artifacts=[{'path':str(output),'sha256':sha(output)}],decision=response['decision'])
                    self.save(task);return response
                with stderr.open('w',encoding='utf-8') as errors,events.open('w',encoding='utf-8') as log:
                    process=subprocess.Popen(self.command(task,output),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                        stderr=errors,text=True,encoding='utf-8',errors='replace',env=env,
                        creationflags=(0x4|subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0,
                        start_new_session=os.name!='nt')
                    if os.name=='nt':job,kernel=_windows_job(process)
                    task['pid']=process.pid;self.save(task)
                    def read():
                        for line in process.stdout:q.put(line)
                        q.put(None)
                    threading.Thread(target=read,daemon=True).start()
                    process.stdin.write(prompt+'\n');process.stdin.close()
                    while True:
                        if time.time()>=task['deadline']:raise TimeoutError('Original task deadline exhausted')
                        if self.owner().get('status') in ('STOP','HOLD'):raise PermissionError('Owner interrupted active worker')
                        try:line=q.get(timeout=min(1,max(.01,task['deadline']-time.time())))
                        except queue.Empty:
                            if process.poll() is not None:break
                            continue
                        if line is None:break
                        log.write(line);log.flush()
                        try:event=json.loads(line)
                        except ValueError:continue
                        if event.get('type')=='thread.started':
                            session=event['thread_id'];old=self.db.execute('SELECT thread_id FROM sessions WHERE role=?',(role,)).fetchone()
                            if old and old[0]!=session:raise RuntimeError('Agent session identity unexpectedly changed')
                            with self.db:self.db.execute('INSERT OR REPLACE INTO sessions VALUES(?,?)',(role,session))
                        if event.get('type')=='turn.completed':completed=True;usage=event.get('usage') or {}
                        if event.get('type')=='turn.started':
                            with self.db:self.db.execute('UPDATE calls SET model_started=1 WHERE id=?',(call_id,))
                        if event.get('type') in ('turn.failed','error'):failure=event
                    code=process.wait(timeout=max(.01,min(5,task['deadline']-time.time())))
                    if code or not completed or not output.exists():raise RuntimeError('Codex failed or incomplete; inspect '+str(stderr))
                    self.guard_after(task)
                    response=json.loads(output.read_text(encoding='utf-8'))
                    jsonschema.validate(response,json.loads(Path(task['schema']).read_text(encoding='utf-8')))
                    task.update(status='COMPLETE',response=str(output),completed_at=time.time(),
                                output_artifacts=[{'path':str(output),'sha256':sha(output)}],decision=response['decision'])
                    self.save(task);return response
            except Exception as exc:
                if hasattr(exc,'aris_usage'):usage=exc.aris_usage
                failure=str(exc)
                task.update(status='INTERRUPTED_BUDGET' if isinstance(exc,TimeoutError) else
                            'HOLD_RESOURCE' if type(exc).__name__=='SubscriptionLimitError' else
                            'HOLD' if isinstance(exc,PermissionError) else 'FAILED',error=str(exc))
                self.save(task);raise
            finally:
                if process is not None and process.poll() is None:terminate_process_tree(process,job,kernel)
                elif kernel is not None:kernel.CloseHandle(job)
                elapsed=time.monotonic()-started
                with self.db:self.db.execute('UPDATE calls SET elapsed=?,status=?,input_tokens=?,output_tokens=?,cached_tokens=? WHERE id=?',
                    (elapsed,task['status'],usage.get('input_tokens'),usage.get('output_tokens'),usage.get('cached_input_tokens'),call_id))
                self.metrics()

    def guard_after(self,task):
        timely_completed=task['status']=='COMPLETE' and task.get('completed_at',float('inf'))<task['deadline']
        if time.time()>=task['deadline'] and not timely_completed:raise TimeoutError('Deadline expired before response acceptance')
        policy=self.owner()
        if policy.get('status')!='RUN' or policy.get('scope')!='literature_pilot' or task['task_type'] not in policy.get('allowed_task_types',[]) or policy.get('allow_financial_backtests') is not False:
            raise PermissionError('Owner stopped or revoked acceptance')
        if sha(task['request'])!=task['input_sha256']:raise ValueError('Request modified before acceptance')
        for artifact in task['input_artifacts']:
            if sha(artifact['path'])!=artifact['sha256']:raise ValueError('Source changed during agent call')

    def metrics(self,persist=True):
        calls=[dict(r) for r in self.db.execute('SELECT * FROM calls ORDER BY started')]
        result={'calls':calls,'sessions':{r['role']:r['thread_id'] for r in self.db.execute('SELECT * FROM sessions')},
                'process_launches':len(calls),'model_invocations':sum(c['model_started'] for c in calls),
                'input_tokens':sum(c['input_tokens'] or 0 for c in calls),
                'output_tokens':sum(c['output_tokens'] or 0 for c in calls),
                'unknown_token_calls':sum(c['model_started'] and (c['input_tokens'] is None or c['output_tokens'] is None) for c in calls),
                'preflight_stops':sum(not c['model_started'] for c in calls),
                'elapsed_seconds':sum(c['elapsed'] for c in calls),'financial_backtests':0,'paid_api_calls':0}
        if persist:write_json(self.root/'logs/resources.json',result)
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['init','run','metrics','owner']);parser.add_argument('value',nargs='?');args=parser.parse_args();o=Orchestrator()
    if args.command=='init':
        if not args.value:parser.error('Expected verified LE02 checkpoint directory')
        checkpoint=Path(args.value).resolve()
        receipt=json.loads((checkpoint/'verified.json').read_text(encoding='utf-8'))
        if receipt.get('status')!='PASS' or not receipt.get('sha256_verified_snapshot_and_restore'):
            raise ValueError('A verified independent LE02 restore is required')
        if not (o.root/'state/owner.json').exists():
            write_json(o.root/'state/owner.json',{'status':'RUN','scope':'literature_pilot',
                'allowed_task_types':list(ROLES),'allow_financial_backtests':False,'max_papers':1,
                'authorization':'Explicit owner init command for the single Kim–Baek pilot',
                'checkpoint':str(checkpoint),'created_at':time.time()})
        for role in o.cfg['agents']:
            target=o.root/'requests'/(role+'.md')
            if not target.exists():shutil.copyfile(ROOT/(role+'.md'),target)
        print('Initialized; existing owner policy, role instructions and usage were preserved.')
    elif args.command=='owner':
        if args.value not in ('RUN','STOP','HOLD'):parser.error('Expected RUN, STOP or HOLD')
        policy=o.owner();policy['status']=args.value;policy['updated_at']=time.time();write_json(o.root/'state/owner.json',policy)
    else:print(json.dumps(o.run(args.value) if args.command=='run' else o.metrics(),ensure_ascii=False))
