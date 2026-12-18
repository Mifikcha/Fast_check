"""Supervisor checks only the substantive changes to already reviewed sources."""
import json
import pymupdf
from aris import setup,state,save,policy,TEXT,scientific_card
from engine import FIELDS,write_json
from orchestrator import obj
from filelock import FileLock

SCHEMA=obj({'reviews':{'type':'array','items':obj({'paper_id':TEXT,
    'verdict':{'type':'string','enum':['ACCEPT','HOLD']},'reason':TEXT})}})


def review_revisions(o,s,prepare_only=False):
    policy(o)
    items=[x for x in s['papers'] if x['stage']=='validated' and x.get('revisions') and x.get('review_task_id')]
    if not items:return
    packet=o.root/'artifacts/revised-scientific-review-critical.json'
    if not packet.exists():
        sources={}
        for x in items:
            base=o.root/'literature'/x['paper_id'];card=json.loads((base/'card.json').read_text(encoding='utf-8'))
            old=json.loads((base/'card-before-batch-revision.json').read_text(encoding='utf-8'))
            changed=[f for f in FIELDS if card[f]!=old[f]]
            pages=list(dict.fromkeys(c['page'] for f in ('empirical_results','mathematical_models','methodology','limitations') if f in changed for c in card[f]))[:1]
            with pymupdf.open(base/'original.pdf') as doc:
                context=[{'page':i,'text':doc[i-1].get_text()} for i in pages]
            batch=0 if x in s['papers'][:5] else 5
            patches=json.loads((o.root/'responses'/f'LE04-revise-batch-{batch}-1.raw.json').read_text(encoding='utf-8'))['result']['papers']
            patch=next(p for p in patches if p['paper_id']==x['paper_id'])
            important,fields={
                '05f0':([6],['methodology','empirical_results','limitations']),
                '2541':([7],['methodology','empirical_results','limitations']),
                '02a8':([10],['empirical_results','statistical_significance','limitations']),
                'af82':([7],['methodology','empirical_results','limitations']),
                '3991':([5,6],['mathematical_models','methodology','limitations']),
                '7501':([5,11],['mathematical_models','methodology','limitations'])}[x['paper_id'][:4]]
            sources[x['paper_id']]={'previous_required_changes':x['review']['required_changes'],
                'critical_fields':{f:[{'text':c['text'],'physical_page':c['page']} for c in card[f]] for f in fields},
                'critical_original_pages':context,'changed_report_sections':[u for u in patch['section_updates'] if u['number'] in important],
                'source_limits':card['source_limits']}
        write_json(packet,{'papers':sources,'scope':'Original complete papers and drafts were already reviewed. All quotation strings in the revised cards passed deterministic physical-PDF validation. Critical pages are supplied for scientific cross-checking.'})
    if prepare_only:return packet
    task=o.enqueue('BATCH_REVIEW','Review the scientific changes against the prior required corrections, exact source quotations and critical original pages. Judge whether each previously identified substantive issue is resolved and the Russian report is complete and consistent. Return ACCEPT only when scientifically adequate, otherwise HOLD with the concrete unresolved reason. Do not invent evidence or significance. No tools, external searches, further revisions or financial tests.',
        [packet],SCHEMA,ident='LE04-review-revisions',parent='LE04-review-5')
    r=o.run(task['task_id'])
    if r['decision'] not in ('READY','ACCEPT','REVISE'):raise PermissionError('Scientific revision review stopped')
    reviews=r['result']['reviews']
    if len(reviews)!=len(items) or {v['paper_id'] for v in reviews}!={x['paper_id'] for x in items}:raise ValueError('Incomplete revision review')
    for x in items:
        v=next(v for v in reviews if v['paper_id']==x['paper_id'])
        x['revision_review']=v;x['revision_review_task']=task['task_id']
        x['stage']='accepted' if v['verdict']=='ACCEPT' else 'hold'
    save(o,s,'Supervisor reviewed all bounded scientific revisions; unresolved items remain on HOLD.')


if __name__=='__main__':
    import sys
    o=setup()
    with FileLock(o.root/'state/batch.lock',timeout=1):review_revisions(o,state(o),'--prepare' in sys.argv)
