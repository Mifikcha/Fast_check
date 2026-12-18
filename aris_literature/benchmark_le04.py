"""One explicitly separate same-PDF comparator; never substitutes for the ten new papers."""
import json
from pathlib import Path
import shutil
import time
from filelock import FileLock
from aris import setup,state,extract_one,policy,pdf_literal,scientific_card,TEXT
from engine import ROOT,FIELDS,sha,write_json,validate_extraction
from orchestrator import obj
from pilot_le03 import SCHEMAS
from memory import validate_memory_evidence
import pymupdf


def run(o):
    policy(o);old=ROOT.parent/'aris_workspace/literature/kim-baek-le03'
    folder=o.root/'literature/benchmark-kim';folder.mkdir(exist_ok=True)
    source=json.loads((old/'source.json').read_text(encoding='utf-8'))
    plan=o.root/'experiments/kim-benchmark-plan.json'
    if not plan.exists():write_json(plan,{'at':time.time(),'purpose':'Same original PDF, STANDARD level, source-backed card + scientific review + one untested hypothesis, compared with successful LE03 core calls only.',
          'not_part_of_ten_new_publications':True,'publish_duplicate_to_memory':False,'original_cards_immutable':True,
          'pdf_sha256':source['pdf_sha256'],'budget':'Same owner-approved LE04 budget; no additional window',
          'quality_gate':'Supervisor must find no material scientific loss against LE03, not a claim-count target',
          'latency_limit':'Original 600-second deadlines per new task; no reset after failure'})
    for name in ('original.pdf','full.md'):
        if not (folder/name).exists():shutil.copyfile(old/name,folder/name)
    assert sha(folder/'original.pdf')==source['pdf_sha256']
    if not (folder/'original-pages').exists():shutil.copytree(old/'original-pages',folder/'original-pages')
    source['original_page_images']=str(folder/'original-pages')
    for name,value in [('source.json',source),('reading.json',{'metadata':source['metadata'],'pdf_sha256':source['pdf_sha256'],
         'physical_pages':13,'original_pdf_pages':source['pdf_pages'],
         'mineru_math_and_table_lines':[line for line in source['mineru_markdown'].splitlines() if '$' in line or line.lstrip().startswith('|')],
         'original_page_images':[str(folder/'original-pages'/f'{i+1}.png') for i in range(13)]})]:
        if not (folder/name).exists():write_json(folder/name,value)
    item={'paper_id':'benchmark-kim','metadata':source['metadata'],'level':'STANDARD','pages':13,'stage':'parsed','benchmark':True}
    extract_one(o,state(o),item)
    packet=o.root/'experiments/kim-review-input.json'
    if not packet.exists():write_json(packet,{'new_card':scientific_card(json.loads((folder/'card.json').read_text(encoding='utf-8'))),
        'new_report_ru':(folder/'report.md').read_text(encoding='utf-8'),
        'reference_LE03_card':scientific_card(json.loads((old/'card.json').read_text(encoding='utf-8'))),
        'original_pdf_pages':source['pdf_pages'],
        'prior_aris_memory':json.loads((old/'prior-context.json').read_text(encoding='utf-8'))['chunks']})
    schema=obj({**SCHEMAS['review']['properties'],
                'quality_vs_le03':{'type':'string','enum':['NO_MATERIAL_LOSS','MATERIAL_LOSS','UNCERTAIN']},'quality_rationale':TEXT})
    task=o.enqueue('BATCH_REVIEW','Review the new STANDARD card and Russian report against the same original 13-page PDF and reference LE03 card. Judge substantive scientific quality, not number of claims: research question, HAR/HAR-NN mathematical variables and assumptions, design/data/splits, actual benchmarks and scaled metrics, significance versus descriptive superiority, contradictions, limitations and relevance. Inspect all supplied primary pages and record concrete omissions or distortions. Return quality_vs_le03 honestly; do not assume the new pipeline is better. Quotes were already technically validated, no extra AI validation task is needed. Also perform the same scientific retrieval-review scope as LE03: formulate one falsifiable untested hypothesis with primary-page and exact supplied prior-memory citations, mathematical variables, prospective data/test/falsification, novelty unverified / empirical not_tested. No financial experiment. This is a separate engineering comparator, not a new paper for the ten-source pilot and not an independent empirical replication.',
        [packet,folder/'original.pdf',folder/'source.json'],schema,ident='LE04-benchmark-kim-review',parent=item['task_id'])
    response=o.run(task['task_id']);result=json.loads(json.dumps(response['result']))
    with pymupdf.open(folder/'original.pdf') as doc:pages=[p.get_text() for p in doc]
    for e in result['paper_evidence']:
        literal=pdf_literal(e['quote'],pages[e['page']-1])
        if literal is not None:e['quote']=literal
        validate_extraction({k:([{'text':result['hypothesis']['motivation'],'kind':'hypothesis',**e}] if k=='research_gaps' else []) for k in FIELDS},pages)
    if not result['paper_evidence'] or not result['prior_memory_evidence']:raise ValueError('Comparator review missing source evidence')
    prior=json.loads(packet.read_text(encoding='utf-8'))['prior_aris_memory']
    validate_memory_evidence(result['prior_memory_evidence'],prior)
    write_json(folder/'review.json',result)
    calls=[c for c in o.metrics(persist=False)['calls'] if c['task_id'].startswith('LE04-benchmark-kim')]
    baseline=json.loads((o.root/'artifacts/le03-resource-baseline.json').read_text(encoding='utf-8'))
    known=all(c['input_tokens'] is not None and c['output_tokens'] is not None for c in calls if c['model_started'])
    total=sum((c['input_tokens'] or 0)+(c['output_tokens'] or 0) for c in calls)
    reduction=1-total/baseline['total_tokens'] if known else None
    quality=response['decision']=='ACCEPT' and result['quality_vs_le03']=='NO_MATERIAL_LOSS'
    write_json(o.root/'experiments/kim-benchmark-result.json',{'status':'PASS' if known and quality and reduction>=.70 else 'PARTIAL',
         'same_pdf_sha256':source['pdf_sha256'],'same_physical_pages':13,'level':'STANDARD','reference_core_tokens':baseline['total_tokens'],
         'actual_new_core_tokens':total if known else None,'token_reduction_fraction':reduction,
         'cached_input_tokens':sum(c['cached_tokens'] or 0 for c in calls),'uncached_input_tokens':sum((c['input_tokens'] or 0)-(c['cached_tokens'] or 0) for c in calls),
         'quality_vs_le03':result['quality_vs_le03'],'quality_rationale':result['quality_rationale'],
         'model_turns':sum(c['model_started'] for c in calls),'elapsed_process_seconds':sum(c['elapsed'] for c in calls),
         'calls':calls,'new_publication_count_contribution':0,'indexed_duplicate':False,
         'limitations':'Same-family scientific review, no independent empirical replication. PDF/MinerU reused identically; acquisition/conversion latency is not compared. All attempts counted; totals include cache, which is not assumed free.'})
    print(json.dumps({'status':'PASS' if known and quality and reduction>=.70 else 'PARTIAL','new_core_tokens':total,'reduction':reduction}))


if __name__=='__main__':
    o=setup()
    with FileLock(o.root/'state/batch.lock',timeout=1):run(o)
