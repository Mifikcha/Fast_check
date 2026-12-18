"""Batch scientific corrections assigned by Supervisor; preserve all original evidence."""
import json
import re
import shutil
import time
import pymupdf
from filelock import FileLock
from aris import setup,state,save,policy,scientific_card,pdf_literal,TEXT
from engine import FIELDS,sha,write_json,validate_extraction
from orchestrator import obj
from pilot_le03 import CLAIM

UPDATE=obj({'field':{'type':'string','enum':FIELDS},'claims':{'type':'array','items':CLAIM}})
SECTION=obj({'number':{'type':'integer','minimum':1,'maximum':15},'text':TEXT})
PATCH=obj({'papers':{'type':'array','items':obj({'paper_id':TEXT,'field_updates':{'type':'array','items':UPDATE},
              'section_updates':{'type':'array','items':SECTION},'source_limits':TEXT,'rationale':TEXT})}})


def revise(o,s,index):
    items=[x for x in s['papers'][index:index+5] if x['stage'] in ('revision_required','revision_running')]
    if not items:return
    policy(o);packet=o.root/'artifacts'/f'revision-batch-{index}-input.json'
    if not packet.exists():
        sources={}
        for x in items:
            base=o.root/'literature'/x['paper_id']
            for name in ('card.json','report.md','validation.json'):
                dest=base/(__import__('pathlib').Path(name).stem+'-before-batch-revision'+__import__('pathlib').Path(name).suffix)
                if not dest.exists():shutil.copyfile(base/name,dest)
            source=json.loads((base/'reading.json').read_text(encoding='utf-8'))
            sources[x['paper_id']]={'card':scientific_card(json.loads((base/'card.json').read_text(encoding='utf-8'))),
                'report':(base/'report.md').read_text(encoding='utf-8'),
                'supervisor_review':{k:x['review'][k] for k in ('verdict','reason','required_changes')},
                'original_pdf_pages':source['original_pdf_pages'],
                'interpretation_aids_NOT_quotes':source.get('mineru_math_and_table_lines',[]) if index==0 else []}
        write_json(packet,{'papers':sources})
    task=o.enqueue('LITERATURE_STANDARD',
        'Perform only the substantive scientific revisions requested by Supervisor for each supplied paper. '
        'All complete originals were read in the previous extraction. Return a patch for each paper. '
        'For each changed field return its complete replacement claims array. Preserve unaffected claims verbatim. '
        'Every changed claim must have one exact contiguous quote copied from original_pdf_pages with physical page; '
        'never quote interpretation aids. Split composite claims where necessary. No target claim counts. '
        'Replace the bodies of all affected numbered Russian report sections, with substantive explanations, '
        'actual numerical evidence and explicit limits. Supply section text without heading. '
        'Keep all 15 existing sections, and preserve the Supervisor ARIS comparison in section 12. '
        'If a source cannot support a requested claim, state the limitation. No invented significance or profits. '
        'No tools, financial experiments or external searches. This is one bounded revision per paper.',
        [packet]+[o.root/'literature'/x['paper_id']/'original.pdf' for x in items],PATCH,
        ident=f'LE04-revise-batch-{index}',parent=items[0]['review_task_id'])
    response=o.run(task['task_id'])
    if response['decision'] not in ('READY','ACCEPT','REVISE'):raise PermissionError('Batch scientific revision stopped')
    patches=response['result']['papers']
    if len(patches)!=len(items) or {p['paper_id'] for p in patches}!={x['paper_id'] for x in items}:
        raise ValueError('Incomplete batch revision')
    selection=o.root/'checkpoints'/f'revision-citation-selection-{index}.json'
    choices=json.loads(selection.read_text(encoding='utf-8')) if selection.exists() else None
    if choices and choices['response_sha256']!=sha(o.task(task['task_id'])['response']):
        raise ValueError('Reviewed quotation response changed')
    prepared=[]
    for x in items:
        base=o.root/'literature'/x['paper_id'];p=next(p for p in patches if p['paper_id']==x['paper_id'])
        card=json.loads((base/'card-before-batch-revision.json').read_text(encoding='utf-8'))
        if len({u['field'] for u in p['field_updates']})!=len(p['field_updates']):raise ValueError('Duplicate field patch')
        for u in p['field_updates']:card[u['field']]=u['claims']
        with pymupdf.open(base/'original.pdf') as doc:pages=[page.get_text() for page in doc]
        for choice in (choices or {}).get('choices',[]):
            if choice['paper_id']==x['paper_id']:
                claim=card[choice['field']][choice['index']]
                if claim['quote']!=choice['model_quote']:raise ValueError('Reviewed quotation changed')
                claim['quote']=choice['literal_quote']
                if 'page' in choice:claim['page']=choice['page']
        for field in FIELDS:
            for claim in card[field]:
                if 1<=claim['page']<=len(pages):
                    literal=pdf_literal(claim['quote'],pages[claim['page']-1])
                    if literal is not None:claim['quote']=literal
        evidence=validate_extraction({f:card[f] for f in FIELDS},pages)
        card.update(evidence_references=evidence,source_limits=p['source_limits'],extraction_provider='Codex_Executor_LE04_batch_revision')
        report=(base/'report-before-batch-revision.md').read_text(encoding='utf-8')
        if len({u['number'] for u in p['section_updates']})!=len(p['section_updates']):raise ValueError('Duplicate section patch')
        for u in p['section_updates']:
            pattern=rf'(?ms)^(#{{1,4}}\s*{u["number"]}\. [^\n]*\n).*?(?=^#{{1,4}}\s*\d+\. |\Z)'
            report,n=re.subn(pattern,lambda m:m[1]+'\n'+u['text']+'\n\n',report,count=1)
            if n!=1:raise ValueError('Missing report section '+str(u['number']))
        if '### Сопоставление с конкретными исследованиями ARIS (Supervisor)' not in report:
            r=x['review'];addition='### Сопоставление с конкретными исследованиями ARIS (Supervisor)\n\n'+r['aris_comparison']+'\n\n'
            for e in r['prior_memory_evidence']:addition+='- '+e['canonical_source_path']+'; doc `'+e['document_id']+'`: «'+e['quote']+'»\n'
            report=re.sub(r'(?m)^(#{1,4}\s*13\. )',lambda m:addition+'\n'+m[1],report,count=1)
        prepared.append((x,base,card,report,evidence,p,len(pages)))
    for x,base,card,report,evidence,p,page_count in prepared:
        write_json(base/'card.json',card);(base/'report.md').write_text(report,encoding='utf-8')
        write_json(base/'validation.json',{'status':'PASS','claims':len(evidence),'pages':page_count,'pdf_sha256':sha(base/'original.pdf'),
                   'card_sha256':sha(base/'card.json'),'review_status':'awaiting_scientific_review','task_id':task['task_id']})
        write_json(base/'batch-revision-receipt.json',{'task_id':task['task_id'],'rationale':p['rationale'],'card_sha256':sha(base/'card.json')})
        x.update(stage='validated',revisions=1)
    save(o,s,'Batch scientific revisions validated against original PDF: '+str(index))


if __name__=='__main__':
    o=setup()
    with FileLock(o.root/'state/batch.lock',timeout=1):
        s=state(o)
        for index in (0,5):revise(o,s,index)
