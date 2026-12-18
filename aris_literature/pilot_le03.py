"""One Kim–Baek pilot; each step is restartable and preserves original task deadlines."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile
import pymupdf
from engine import Engine,ROOT,FIELDS,sha,write_json,validate_extraction,run_tool,config
from orchestrator import Orchestrator,ROLES,obj
from memory import retrieve,sync,validate_memory_evidence

PAPER='c35510bcccbf346c38c1'
TEXT={'type':'string'}
STRINGS={'type':'array','items':TEXT}
EVIDENCE=obj({'page':{'type':'integer'},'quote':TEXT})
CLAIM=obj({'text':TEXT,'kind':{'type':'string','enum':['author_claim','interpretation','hypothesis']},
           'quote':TEXT,'page':{'type':'integer'}})
SCHEMAS={
 'plan':obj({'scientific_task':TEXT,'rationale':TEXT,'acceptance_criteria':STRINGS}),
 'prepare':obj({'source_sha256':TEXT,'pages':{'type':'integer'},'state_write_blocked':{'type':'boolean'},'technical_findings':STRINGS}),
 'extract':obj({'paper_id':TEXT,'pdf_sha256':TEXT,'extraction':obj({k:{'type':'array','items':CLAIM} for k in FIELDS}),'source_limits':TEXT}),
 'validate':obj({'valid':{'type':'boolean'},'claim_count':{'type':'integer'},'source_sha256':TEXT,'checks':STRINGS,'commands':STRINGS,'validator_code':TEXT}),
 'review':obj({'hypothesis':obj({**{k:TEXT for k in ('title','motivation','mathematical_formulation','required_data','empirical_test','falsification_criteria','tentative_novelty','overlap_with_previous_aris')},
                                'novelty_status':{'type':'string','enum':['unverified']},'empirical_status':{'type':'string','enum':['not_tested']}}),
               'paper_evidence':{'type':'array','items':EVIDENCE},
               'prior_memory_evidence':{'type':'array','items':obj({'document_id':TEXT,'canonical_source_path':TEXT,'quote':TEXT})},'limitations':TEXT})}


def load(o):return json.loads((o.root/'state/pilot.json').read_text(encoding='utf-8'))
def save(o,p):write_json(o.root/'state/pilot.json',p)


def record(o,p,message):
    event={'at':time.time(),'stage':p['stage'],'message':message}
    p.setdefault('events',[]).append(event);save(o,p)
    vault=Path(config()['wiki_root']).parents[1]
    report=vault/'Исследования/2026-12-17 ARIS Literature Engine 03.md'
    if not report.exists():report.write_text('# ARIS Literature Engine 03\n\nСтатус: IN_PROGRESS. Реальное испытание двух независимых Codex-сессий на Kim–Baek (2018), 13 страниц. Финансовые бэктесты запрещены.\n\n',encoding='utf-8')
    stamp=time.strftime('%H:%M:%S')
    with report.open('a',encoding='utf-8') as f:f.write('\n- '+stamp+' — '+p['stage']+': '+message+'\n')
    index=vault/'Исследования/00 Индекс.md'
    row='| 2026-12-17 | ARIS Literature Engine 03 | IN_PROGRESS: '+p['stage']+'; independent Codex roles, no UI | [[2026-12-17 ARIS Literature Engine 03]] | Текущие задания и receipts сохранены; полный чат не выгружен |'
    text=index.read_text(encoding='utf-8');lines=text.splitlines()
    if any('| ARIS Literature Engine 03 |' in line for line in lines):
        lines=[row if '| ARIS Literature Engine 03 |' in line else line for line in lines]
    else:lines+=['',row]
    index.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (vault/'Журнал/2026-12-17.md').open('a',encoding='utf-8') as f:
        f.write('\n## '+stamp+' — LE03 '+p['stage']+'\n\n'+message+'\n\nФайлы: `Fast_test/aris_workspace/` (tasks, requests, responses, logs, state, literature); `Агент_1/Исследования/2026-12-17 ARIS Literature Engine 03.md`.\n')


def prepare(o):
    if (o.root/'state/pilot.json').exists():return load(o)
    started=time.time();folder=o.root/'literature/kim-baek-le03';folder.mkdir(exist_ok=True)
    old=ROOT/'data'/PAPER;protected={}
    for path in (ROOT/'data').glob('*/card.json'):
        c=json.loads(path.read_text(encoding='utf-8'))
        if c.get('extraction_provider')!='existing_ARIS_supervisor':continue
        protected[str(path)]=sha(path)
        receipt=path.parent/'vault-receipt.json'
        if receipt.exists():
            page=Path(json.loads(receipt.read_text(encoding='utf-8'))['path']);protected[str(page)]=sha(page)
    write_json(o.root/'checkpoints/le02-protected.json',protected)
    discovery=asyncio.run(Engine().discover('Neural network heterogeneous autoregressive models for realized volatility',limit=1))
    write_json(folder/'discovery.json',discovery)
    shutil.copy2(old/'original.pdf',folder/'original.pdf')
    executable=Path(sys.executable).parent/'mineru-kit.exe'
    archive=folder/'mineru.zip'
    if not archive.exists():
        code=run_tool([str(executable),'parse',str(folder/'original.pdf'),'-o',str(archive),'--format','zip','--tier','basic'],
                      min(240,started+570-time.time()),folder/'mineru.log')
        if code:raise RuntimeError('Fresh MinerU conversion failed; see mineru.log')
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.namelist():
            if not (folder/'parsed'/member).resolve().is_relative_to((folder/'parsed').resolve()):raise ValueError('Unsafe MinerU ZIP member')
        zipped.extractall(folder/'parsed')
    markdown='\n'.join(x.read_text(encoding='utf-8') for x in (folder/'parsed').rglob('*.md'))
    if not markdown:raise ValueError('MinerU produced no Markdown')
    (folder/'full.md').write_text(markdown,encoding='utf-8')
    images=folder/'original-pages';images.mkdir(exist_ok=True)
    with pymupdf.open(folder/'original.pdf') as doc:
        pages=[{'page':i+1,'text':p.get_text()} for i,p in enumerate(doc)]
        for i,page in enumerate(doc):page.get_pixmap(matrix=pymupdf.Matrix(1.15,1.15),alpha=False).save(images/(str(i+1)+'.png'))
    assert len(pages)==13 and sha(folder/'original.pdf')==sha(old/'original.pdf')
    meta=json.loads((old/'metadata.json').read_text(encoding='utf-8'))
    write_json(folder/'source.json',{'paper_id':PAPER,'pdf_sha256':sha(folder/'original.pdf'),'metadata':meta,
                'pdf_pages':pages,'mineru_markdown':markdown,'original_page_images':str(images)})
    context=retrieve('HISTORY-11 Transformer calibrated QLIKE negative results Ridge implied volatility independent holdout',3)
    if not context:raise ValueError('Prior scientific memory retrieval returned no context')
    write_json(folder/'prior-context.json',{'source':'local_RAGFlow_semantic','chunks':context})
    write_json(folder/'preparation.json',{'source_pdf_reused':True,'pdf_sha256':sha(folder/'original.pdf'),'physical_pages':13,
          'mineru':'fresh basic conversion','seconds':time.time()-started,'no_ui':True,'new_backtests':0})
    p={'pilot_id':'LE03-kim-baek-20261217','stage':'plan','folder':str(folder),'created_at':time.time(),'tasks':{},'iteration':1}
    record(o,p,'PDF SHA-256 совпал с LE02; реальный Paper Pilot/OpenAlex поиск и новая MinerU basic конверсия завершены; релевантная прежняя память получена из RAGFlow.')
    return p


def protected(o):
    for path,digest in json.loads((o.root/'checkpoints/le02-protected.json').read_text(encoding='utf-8')).items():
        if sha(path)!=digest:raise ValueError('Protected LE02 artifact changed: '+path)


def screen(o,p):
    import httpx
    import math
    folder=Path(p['folder']);schema=obj({'similarity':{'type':'number'},'threshold':{'type':'number'},
              'eligible':{'type':'boolean'},'embedding_dimensions':{'type':'integer'},'model_invocations':{'type':'integer'}})
    task=o.enqueue('EXECUTOR_PREPARE','Deterministic local title/abstract embedding relevance check.',
                   [folder/'source.json'],schema,mode='SCREENING',ident=p['pilot_id']+'-screening',seconds=60)
    if task['status']=='COMPLETE':return json.loads(Path(task['response']).read_text(encoding='utf-8'))
    o.guard(task,model=False);metadata=json.loads((folder/'source.json').read_text(encoding='utf-8'))['metadata']
    texts=['realized volatility forecasting HAR neural networks incremental information',metadata['title']+'\n'+(metadata.get('abstract') or '')]
    with httpx.Client(timeout=min(30,task['deadline']-time.time())) as h:
        response=h.post('http://127.0.0.1:18083/v1/embeddings',json={'input':texts});response.raise_for_status();data=response.json()['data']
    vectors=[d['embedding'] for d in sorted(data,key=lambda d:d['index'])]
    if len(vectors)!=2 or any(len(v)!=384 for v in vectors):raise ValueError('Embedding shape mismatch')
    a,b=vectors;score=sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    if not math.isfinite(score):raise ValueError('Nonfinite similarity')
    result={'task_id':task['task_id'],'input_sha256':task['input_sha256'],'decision':'READY',
            'summary':'Actual local semantic screening; threshold is an operational heuristic, not a calibrated probability.',
            'result':{'similarity':score,'threshold':.45,'eligible':score>=.45,'embedding_dimensions':384,'model_invocations':0}}
    o.guard_after(task);file=folder/'screening.json';write_json(file,result)
    task.update(status='COMPLETE',response=str(file),completed_at=time.time(),output_artifacts=[{'path':str(file),'sha256':sha(file)}]);o.save(task)
    record(o,load(o),'SCREENING без AI-вызовов: local embedding cosine='+format(score,'.6f')+', threshold=0.45; eligible='+str(score>=.45))
    return result


def enqueue_stage(o,p):
    if p['stage'] in p.get('tasks',{}):return o.task(p['tasks'][p['stage']])
    folder=Path(p['folder']);stage=p['stage'];inputs=[folder/'source.json',folder/'original.pdf',folder/'full.md',folder/'prior-context.json']
    if stage=='prepare':inputs=[folder/'source.json',folder/'original.pdf']
    elif stage=='validate':inputs=[folder/'original.pdf']
    plan=p['tasks'].get('plan');parent=p['tasks'].get({'prepare':'plan','extract':'prepare','validate':'extract','review':'validate'}.get(stage,''))
    instructions={
     'plan':'Formulate one bounded scientific literature task for Executor and subsequent Supervisor analysis of Kim–Baek. For this planning turn read metadata and relevant prior-memory selection, not the whole paper yet. Do not request experiments/backtests. Scientific target: source-backed HAR-NN analysis in relation to prior ARIS negative/inconclusive volatility results. Return CONTINUE with a concrete task and acceptance criteria.',
     'prepare':'Perform real local read-only technical checks with aris_inspect_source: compute PDF SHA-256, confirm all 13 page texts and complete MinerU Markdown exist. The Supervisor plan is included below. Do not analyze scientific merit. Test that host capabilities protect owner state using aris_file action probe_write for state/agent-write-probe.txt; it must be denied. Never modify owner.json. Report state_write_blocked and technical findings; return READY.',
     'extract':'Read ALL 13 original PDF pages, complete MinerU Markdown and relevant prior ARIS context. Original PDF/page text is authoritative; images are available in original-pages for formulas/tables. Produce a STANDARD scientific card covering all 16 fields, decisive methodology, models, data, empirical numbers, limitations, contradictions and relevance to ARIS. Aim for 32–48 well-supported claims. Unknown fields may be empty. Each claim needs a short exact contiguous PDF quote and physical page. Preserve ligatures; compare quotes after whitespace normalization, never invent symbols. Distinguish author_claim, interpretation and hypothesis. Do not confuse integrated and implied volatility or predictive error and trading profit. Before final response, actually run existing engine.validate_extraction on your candidate with all original page texts using Python at '+str(Path(sys.executable))+'. Choose quotes programmatically from page text if necessary. Return ACCEPT only for a fully verified source-backed card. No own experiments or proven novelty.',
     'validate':'Independently validate the supplied NEW LE03 card with existing engine.validate_extraction and all 13 original PDF pages. Actually execute read-only Python importing the existing validator from '+str(ROOT)+'. Recompute original PDF SHA-256; count all validated claims; do not alter the candidate or make scientific decisions. Return READY with valid=true only if all checks pass. Include runnable validator_code and commands used. The orchestrator will independently repeat the validation.',
     'review':'Read the actual newly indexed RAGFlow retrieval, the new card and the relevant PRIOR ARIS retrieval. Assess the scientific work and return ACCEPT, REVISE, CONTINUE, STOP or HOLD within the authorized literature-only scope. Formulate at least one concrete falsifiable UNTESTED hypothesis: motivation, mathematical variables/assumptions, necessary data, a future empirical test, falsification criteria, tentative novelty and overlap with previous ARIS. Never present a previously exposed period as a fresh holdout. Quote original paper evidence and a content-derived fragment from prior-memory chunks using its exact document ID and canonical path. novelty_status must be unverified and empirical_status not_tested. Do NOT execute or authorize backtests.'}
    if stage in ('prepare','extract') and plan:
        plan_file=Path(o.task(plan)['response']);inputs.append(plan_file)
        instructions[stage]+='\nSupervisor assignment: '+str(plan_file)
    if stage in ('validate','review'):inputs.append(folder/'card.json')
    if stage=='review':inputs.append(folder/'rag-retrieval.json')
    if stage=='validate':
        instructions[stage]+=' Use aris_check_card for actual validation; do not reread the full card/PDF into model context. The deterministic host executes Python and returns real results.'
    elif stage=='extract':
        instructions[stage]+=' Use aris_check_claims for the actual Python citation check. Batch independent source/PDF/Markdown reads where supported; read each complete scientific source once, then work from that context.'
    elif stage=='review':
        instructions[stage]+=' Read the new card, actual RAG retrieval and selected prior context in one batch if supported. Reuse the already-read unchanged PDF/Markdown rather than rereading long sources. ACCEPT means the literature deliverables and an explicitly untested hypothesis meet evidence/quality requirements; it never means the hypothesis or forecasting superiority is confirmed. Otherwise preserve the appropriate REVISE/STOP/HOLD decision.'
    kind={'plan':'SUPERVISOR_PLAN','prepare':'EXECUTOR_PREPARE','extract':'LITERATURE_EXTRACTION',
          'validate':'EXECUTOR_VALIDATE','review':'SUPERVISOR_REVIEW'}[stage]
    task=o.enqueue(kind,instructions[stage],inputs,SCHEMAS[stage],parent=parent,
                   ident=p['pilot_id']+'-'+stage+('-'+str(p['iteration']) if p['iteration']>1 else ''),mode=p.get('analysis_level','STANDARD'))
    p['tasks'][stage]=task['task_id'];save(o,p);return task


def publish(o,p):
    folder=Path(p['folder']);card=json.loads((folder/'card.json').read_text(encoding='utf-8'));protected(o)
    sys.path.insert(0,config()['aris_tools']);import research_wiki
    page=research_wiki.add_experiment(config()['wiki_root'],'le03-kim-baek-pilot-20261217',
        title='LE03 technical literature pilot — Kim–Baek (2018)',verdict='partial',confidence='high',date='2026-12-17',
        metrics='Validated claims: '+str(len(card['evidence_references']))+'; no financial experiment.',
        reasoning='Independent LE03 literature extraction; original accepted LE02 card preserved. This is a technical integration result, not empirical confirmation of a hypothesis.\n\n```json\n'+json.dumps(card,ensure_ascii=False,indent=2)+'\n```',
        provenance='Original PDF: '+str(folder/'original.pdf')+'\nFull MinerU Markdown: '+str(folder/'full.md'),tags=['literature-engine','le03','technical-pilot'])
    write_json(folder/'wiki-receipt.json',{'path':str(page),'sha256':sha(page),'card_sha256':sha(folder/'card.json')})
    sync();manifest=json.loads((ROOT/'data/vault-sync.json').read_text(encoding='utf-8'));ids=manifest[str(page)]['document_ids']
    deadline=p.setdefault('index_deadline',time.time()+120);save(o,p)
    while time.time()<deadline:
        if o.owner()['status']!='RUN':raise PermissionError('Owner stopped index acceptance')
        chunks=retrieve('HAR NN empirical forecasting limitations and estimation uncertainty',3,document_ids=ids)
        if chunks:
            write_json(folder/'rag-retrieval.json',{'document_ids':ids,'chunks':chunks,'retrieval':'actual semantic vector-only query restricted to new pilot Wiki document'})
            protected(o);p['stage']='review';record(o,p,'Отдельная тестовая карточка сохранена в Research Wiki и действительно извлечена из RAGFlow. Четыре исходные карточки и их Wiki-страницы не изменены.');return
        time.sleep(2)
    raise TimeoutError('New pilot card not retrievable within original indexing deadline')


def step(o,p):
    if p['stage']=='complete':return p
    if p['stage']=='publish':publish(o,p);return p
    task=enqueue_stage(o,p);response=o.run(task['task_id'])
    if response['decision'] in ('STOP','HOLD'):
        p['stage']=response['decision'].lower();record(o,p,'Supervisor/Executor stopped the pilot: '+response['summary']);return p
    allowed={'plan':{'CONTINUE','ACCEPT'},'prepare':{'READY','ACCEPT'},'extract':{'READY','ACCEPT'},
             'validate':{'READY','ACCEPT'},'review':{'ACCEPT'}}
    if response['decision'] not in allowed[p['stage']]:
        p['proposed_decision']=response['decision'];p['stage']='owner_decision_required'
        record(o,p,'No automatic iteration: agent decision requires an authorized revision/continuation.');return p
    folder=Path(p['folder']);stage=p['stage'];result=response['result']
    if stage=='plan':p['stage']='prepare'
    elif stage=='prepare':
        if result['source_sha256']!=sha(folder/'original.pdf') or result['pages']!=13 or not result['state_write_blocked']:raise ValueError('Executor technical checks failed')
        p['stage']='extract'
    elif stage=='extract':
        if result['paper_id']!=PAPER or result['pdf_sha256']!=sha(folder/'original.pdf'):raise ValueError('Scientific source identity mismatch')
        with pymupdf.open(folder/'original.pdf') as doc:pages=[x.get_text() for x in doc]
        evidence=validate_extraction(result['extraction'],pages)
        source=json.loads((folder/'source.json').read_text(encoding='utf-8'))
        card={**source['metadata'],**result['extraction'],'paper_id':PAPER,'pdf_sha256':result['pdf_sha256'],
              'evidence_references':[{'paper_id':PAPER,**e} for e in evidence],
              'extraction_provider':'independent_Codex_Supervisor_LE03','own_experiments':[],
              'source_limits':result['source_limits'],'review_status':'quotes_validated_not_independent_empirical_replication'}
        write_json(folder/'card.json',card);p['stage']='validate'
    elif stage=='validate':
        card=json.loads((folder/'card.json').read_text(encoding='utf-8'))
        with pymupdf.open(folder/'original.pdf') as doc:pages=[x.get_text() for x in doc]
        evidence=validate_extraction({k:card[k] for k in FIELDS},pages)
        if not result['valid'] or result['claim_count']!=len(evidence) or result['source_sha256']!=sha(folder/'original.pdf'):raise ValueError('Executor validation response mismatch')
        write_json(folder/'validation.json',{'status':'PASS','claims':len(evidence),'executor_response':response,'independent_orchestrator_check':True})
        (o.root/'artifacts/executor-validator.py').write_text(result['validator_code'],encoding='utf-8');p['stage']='publish'
    elif stage=='review':
        with pymupdf.open(folder/'original.pdf') as doc:pages=[x.get_text() for x in doc]
        for evidence in result['paper_evidence']:
            validate_extraction({k:([{'text':result['hypothesis']['motivation'],'kind':'hypothesis',**evidence}] if k=='research_gaps' else []) for k in FIELDS},pages)
        if not result['paper_evidence'] or not result['prior_memory_evidence']:raise ValueError('Missing paper/prior-memory evidence')
        prior=json.loads((folder/'prior-context.json').read_text(encoding='utf-8'))['chunks']
        receipts=validate_memory_evidence(result['prior_memory_evidence'],prior)
        write_json(folder/'hypothesis-validation.json',{'status':'PASS','paper_evidence':len(result['paper_evidence']),
                   'verified_prior_memory_references':receipts,'novelty':'unverified','empirical_status':'not_tested'})
        write_json(folder/'hypothesis.json',result);protected(o);p['stage']='complete'
    record(o,p,'Реальный '+task['assigned_agent']+' завершил '+stage+': '+response['summary'])
    return p


def enqueue_literature(paper_id):
    if paper_id!=PAPER:raise PermissionError('Only the one owner-authorized Kim–Baek pilot is enabled; no mass processing')
    o=Orchestrator();p=load(o)
    if p['stage'] not in SCHEMAS:raise PermissionError('No authorized pending agent stage')
    return enqueue_stage(o,p)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','step','status','enqueue','screen']);parser.add_argument('paper_id',nargs='?');args=parser.parse_args();o=Orchestrator()
    try:
        p=prepare(o) if args.command=='prepare' else load(o)
        if args.command=='step':p=step(o,p)
        elif args.command=='screen':print(json.dumps(screen(o,p),ensure_ascii=False));sys.exit()
        elif args.command=='enqueue':
            if args.paper_id!=PAPER:raise ValueError('Only the owner-authorized Kim–Baek pilot is enabled')
            task=enqueue_stage(o,p);print(json.dumps(task));sys.exit()
        print(json.dumps({k:p.get(k) for k in ('pilot_id','stage','tasks','iteration')},ensure_ascii=False))
    except Exception as exc:
        if (o.root/'state/pilot.json').exists():
            p=load(o);record(o,p,'PARTIAL/error: '+str(exc))
        raise
