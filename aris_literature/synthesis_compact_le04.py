"""One bounded scientific synthesis using accepted reports and source-backed excerpts."""
import json
import re
import time
from pathlib import Path
from aris import setup,state,save,policy,project_memory,SYNTHESIS,TEXT,pdf_literal,normalize_pdf_text
from engine import ROOT,config,write_json
from memory import validate_memory_evidence
from orchestrator import obj
from filelock import FileLock


def sections(text):
    parts=re.split(r'(?m)^#{1,4}\s*(\d+)\. [^\n]*\n',text)
    return {int(parts[i]):parts[i+1].strip() for i in range(1,len(parts)-1,2)}


def run(o,s,prepare_only=False):
    policy(o)
    if len(s['papers'])!=10 or any(p['stage']!='indexed' for p in s['papers']):
        raise PermissionError('Ten scientifically accepted and retrieved papers are required')
    packet=o.root/'artifacts/synthesis-core-input.json'
    if not packet.exists():
        sources={}
        for item in s['papers']:
            base=o.root/'literature'/item['paper_id'];card=json.loads((base/'card.json').read_text(encoding='utf-8'))
            report=sections((base/'report.md').read_text(encoding='utf-8'))
            # The report contains the reviewed full analysis. Supply its scientific core
            # and all exact citations for the selected evidence fields.
            sources[item['paper_id']]={'title':card['title'],'year':card.get('year'),
                'scientific_report':{str(n):report.get(n,'').split('\n\n')[0] for n in (6,7,10,11,14)},
                'evidence':{f:[{'text':c['text'],'page':c['page'],'quote':c['quote']} for c in
                              (card[f] if len(card[f])<=4 else card[f][:2]+card[f][-2:])]
                            for f in ('mathematical_models','empirical_results','limitations','research_gaps')},
                'retrieval_verified':True}
        old=[]
        for p in (ROOT/'data').glob('*/card.json'):
            c=json.loads(p.read_text(encoding='utf-8'))
            if c.get('extraction_provider')=='existing_ARIS_supervisor':
                old.append({'title':c['title'],'key_ideas':c['key_ideas'][:3],'empirical_results':c['empirical_results'][:3],
                            'limitations':c['limitations'][:2]})
        write_json(packet,{'new_papers':sources,'previous_accepted_literature':old,'prior_aris_memory':project_memory(o),
                          'scope':'Reviewed scientific report sections and selected exact card evidence for synthesis; full cards and reports remain archived. Use source quotes exactly.'})
    if prepare_only:return packet
    schema=obj({**SYNTHESIS['properties'],'paper_coverage':{'type':'array','minItems':10,'maxItems':10,
                'items':obj({'paper_id':TEXT,'contribution':TEXT})}})
    task=o.enqueue('KNOWLEDGE_SYNTHESIS',
        'Perform the cross-document scientific synthesis and formulate exactly five falsifiable research hypotheses in Russian. '
        'Use all ten new papers, prior accepted literature and actual negative/inconclusive ARIS results. '
        'For each paper give its contribution in paper_coverage. Explain links, contradictions, gaps, transfers and possible causes of prior failures. '
        'Each hypothesis combines at least two new papers and across the five uses at least four. Cite exact supplied evidence quotes with paper_id and physical page, '
        'and exact prior-memory excerpts with document_id and canonical_source_path. Explain mechanism, mathematical variables and units, assumptions, '
        'data and chronological prospective test, falsification, overlap, methodological risks. Novelty unverified, empirical not_tested. '
        'Preserve STOP/HOLD and exposed windows. No financial tests, no invented results, no external tools. '
        'This is one bounded synthesis task covering both the map and the five protocols.',
        [packet],schema,ident='LE04-synthesis-focused')
    response=o.run(task['task_id'])
    if response['decision'] not in ('ACCEPT','READY'):raise PermissionError('Scientific synthesis not accepted')
    result=response['result'];source=json.loads(packet.read_text(encoding='utf-8'))
    if {p['paper_id'] for p in result['paper_coverage']}!=set(source['new_papers']):
        raise ValueError('Synthesis does not cover all ten papers')
    all_papers=set()
    for h in result['hypotheses']:
        papers=set()
        for e in h['sources']:
            card=json.loads((o.root/'literature'/e['paper_id']/'card.json').read_text(encoding='utf-8'))
            ref=next((x for x in card['evidence_references'] if x['page']==e['page'] and
                     (normalize_pdf_text(x['quote'])==normalize_pdf_text(e['quote']) or
                      pdf_literal(e['quote'],x['quote'])==' '.join(x['quote'].split()))),None)
            if not ref:raise ValueError('Unverified synthesis quotation')
            e['quote']=ref['quote'];papers.add(e['paper_id'])
        if len(papers)<2 or not h['prior_memory_evidence']:raise ValueError('Missing cross-paper or prior evidence')
        validate_memory_evidence(h['prior_memory_evidence'],source['prior_aris_memory']);all_papers.update(papers)
    if len(all_papers)<4:raise ValueError('Insufficient cross-paper diversity')
    write_json(o.root/'literature/synthesis.json',result)
    note=Path(config()['wiki_root']).parents[1]/'Исследования/2026-12-17 ARIS LE04 синтез и пять гипотез.md'
    if note.exists():raise PermissionError('Existing owner note must be preserved')
    text='# ARIS LE04 — синтез и пять гипотез\n\nНовизна не установлена. Эмпирическая проверка не проводилась. Финансовых бэктестов не было.\n\n'+result['cross_paper_synthesis']+'\n'
    for i,h in enumerate(result['hypotheses'],1):
        text+=f'\n## {i}. {h["title"]}\n'
        for key,value in h.items():
            if key=='title':continue
            text+='\n### '+key+'\n\n'+(value if isinstance(value,str) else '<<JSON>>'+json.dumps(value,ensure_ascii=False,indent=2)+'<<END>>')+'\n'
    text+='\nПакет источников и исходный ответ сохранены в aris_workspace_le04.\n'
    note.write_text(text.replace('<<JSON>>','\n```json\n').replace('<<END>>','\n```'),encoding='utf-8')
    s['stage']='final_indexing';save(o,s,'Scientific synthesis and five untested hypotheses accepted; exact citations verified.')


if __name__=='__main__':
    import sys
    o=setup()
    with FileLock(o.root/'state/batch.lock',timeout=1):run(o,state(o),'--prepare' in sys.argv)
