"""Reproducible local RAGFlow mirror of canonical scientific notes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import httpx
from engine import Engine,ROOT,config,rag_token,sha,write_json


def validate_memory_evidence(evidence,chunks):
    """A document may contribute multiple chunks; verify within any exact matching chunk."""
    receipts=[]
    for item in evidence:
        quote=' '.join(item['quote'].split())
        matches=[c for c in chunks if c.get('document_id')==item['document_id']
                 and c.get('canonical_source_path')==item['canonical_source_path']
                 and quote and quote in ' '.join(c['content'].split())]
        if not matches:raise ValueError('Prior-memory citation not verified')
        receipts.append({**item,'matched_chunk_id':matches[0].get('id'),
                         'content_sha256':hashlib.sha256(matches[0]['content'].encode()).hexdigest()})
    return receipts

def retrieve(question,limit=5,document_ids=None):
    cfg=config()
    if not cfg['enabled']: return []
    current={}
    manifest=ROOT/'data'/'vault-sync.json'
    if manifest.exists():
        for path,source in json.loads(manifest.read_text(encoding='utf-8')).items():
            current.update({ident:path for ident in source['document_ids']})
    for receipt in (ROOT/'data').glob('*/ragflow.json'):
        vault=receipt.parent/'vault-receipt.json'
        path=json.loads(vault.read_text(encoding='utf-8'))['path'] if vault.exists() else str(receipt.parent/'card.json')
        current.update({d['id']:path for d in json.loads(receipt.read_text(encoding='utf-8'))})
    request={'question':question,'dataset_ids':[cfg['ragflow_dataset']],
             'vector_similarity_weight':1.0,'similarity_threshold':0.2,'page_size':min(limit,8),'top_k':min(limit,8)}
    if document_ids is not None:
        if not set(document_ids).issubset(current): raise ValueError('Requested document is outside current scientific index')
        request['document_ids']=list(document_ids)
    elif current: request['document_ids']=sorted(current)
    with httpx.Client(timeout=30,headers={'Authorization':'Bearer '+rag_token(ROOT/'data')}) as h:
        r=h.post(cfg['ragflow_url']+'/api/v1/retrieval',json=request)
        r.raise_for_status();body=r.json()
        if body.get('code')!=0: raise RuntimeError('RAGFlow retrieval failed')
        chunks=body.get('data',{}).get('chunks',[])[:limit]
        for chunk in chunks:
            chunk['canonical_source_path']=current.get(chunk.get('document_id') or chunk.get('doc_id'))
        return chunks

def sync(budget_seconds=570):
    cfg=config();engine=Engine();engine.enabled()
    wiki=Path(cfg['wiki_root']);agent=wiki.parents[1]
    files=sorted(set(wiki.rglob('*.md'))|set((agent/'Исследования').glob('*.md')))
    path=ROOT/'data'/'vault-sync.json'
    manifest=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if not 0<budget_seconds<=570:raise ValueError('Invalid memory-sync budget')
    started=time.monotonic();deadline=started+budget_seconds;uploaded=skipped=0
    base=cfg['ragflow_url']+'/api/v1/datasets/'+cfg['ragflow_dataset']
    with httpx.Client(timeout=30,headers={'Authorization':'Bearer '+rag_token(ROOT/'data')}) as h:
        def request(method,url,**kwargs):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Original memory-sync budget exhausted')
            return h.request(method,url,timeout=min(30,remaining),**kwargs)
        remote_ids=set();page=1
        while True:
            response=request('GET',base+'/documents',params={'page_size':100,'page':page});response.raise_for_status();listed=response.json()
            if listed.get('code')!=0: raise RuntimeError('Cannot inspect derived index')
            data=listed.get('data') or {};docs=data.get('docs',[]) if isinstance(data,dict) else data
            remote_ids.update(d['id'] for d in docs)
            if len(docs)<100: break
            page+=1
        for file in files:
            if time.monotonic()>deadline-35: break
            raw=file.read_bytes();digest=hashlib.sha256(raw).hexdigest();key=str(file)
            if key in manifest and manifest[key]['sha256']==digest and manifest[key].get('embedding_contract')=='all-windows-v2' and set(manifest[key]['document_ids']).issubset(remote_ids):
                skipped+=1;continue
            name='vault-'+hashlib.sha256(key.encode()).hexdigest()[:12]+'-'+digest+'.md'
            response=request('GET',base+'/documents',params={'keywords':name});response.raise_for_status();listed=response.json()
            if listed.get('code')!=0: raise RuntimeError('Vault document listing failed')
            data=listed.get('data') or {};docs=data.get('docs',[]) if isinstance(data,dict) else data
            docs=[d for d in docs if d.get('name')==name]
            if not docs:
                text='# Canonical source: '+key+'\n\n'+raw.decode('utf-8-sig')
                response=request('POST',base+'/documents',files={'file':(name,text.encode('utf-8'),'text/markdown')})
                response.raise_for_status();body=response.json()
                if body.get('code')!=0: raise RuntimeError('Vault upload failed')
                docs=body['data'];uploaded+=1
            ids=[d['id'] for d in docs]
            response=request('POST',base+'/chunks',json={'document_ids':ids});response.raise_for_status()
            if response.json().get('code')!=0: raise RuntimeError('Vault parse request failed')
            manifest[key]={'sha256':digest,'document_ids':ids,'name':name,'state':'indexing','embedding_contract':'all-windows-v2'}
            write_json(path,manifest)
    receipt={'sources':len(files),'manifest_sources':len(manifest),'uploaded':uploaded,'skipped':skipped,
             'elapsed_seconds':time.monotonic()-started,'all_indexed_verified':False}
    write_json(ROOT/'data'/'vault-sync-receipt.json',receipt);print(json.dumps(receipt))

def request_gap(question,source):
    engine=Engine();engine.enabled()
    ident=hashlib.sha256(question.casefold().strip().encode()).hexdigest()[:20]
    engine.db.execute('CREATE TABLE IF NOT EXISTS literature_requests(id TEXT PRIMARY KEY,question TEXT,source TEXT,status TEXT)')
    with engine.db: engine.db.execute('INSERT OR IGNORE INTO literature_requests VALUES(?,?,?,?)',(ident,question,source,'pending'))
    return ident


def verify_index():
    cfg=config();Engine().enabled()
    manifest=json.loads((ROOT/'data'/'vault-sync.json').read_text(encoding='utf-8'))
    active={ident for source in manifest.values() for ident in source['document_ids']}
    documents={};page=1
    with httpx.Client(timeout=30,headers={'Authorization':'Bearer '+rag_token(ROOT/'data')}) as h:
        while True:
            response=h.get(cfg['ragflow_url']+'/api/v1/datasets/'+cfg['ragflow_dataset']+'/documents',params={'page_size':100,'page':page})
            response.raise_for_status();body=response.json()
            if body.get('code')!=0: raise RuntimeError('Index inspection failed')
            data=body.get('data') or {};rows=data.get('docs',[]) if isinstance(data,dict) else data
            documents.update({d['id']:d for d in rows})
            if len(rows)<100: break
            page+=1
    from collections import Counter
    selected=[documents[i] for i in active if i in documents]
    result={'at':time.time(),'remote_documents':len(documents),'canonical_sources':len(manifest),
            'active_documents':len(selected),'states':dict(Counter(d['ingestion_status'] for d in selected)),
            'chunks':sum(d.get('chunk_count',0) for d in selected),
            'all_indexed_verified':bool(active) and len(selected)==len(active) and all(d['ingestion_status']=='COMPLETED' and d.get('chunk_count',0)>0 for d in selected)}
    write_json(ROOT/'data'/'vault-index-audit.json',result)
    return result

def work_gap():
    import asyncio
    engine=Engine();engine.enabled()
    row=engine.db.execute("SELECT * FROM literature_requests WHERE status='pending' LIMIT 1").fetchone()
    if not row: return {'status':'idle'}
    result=asyncio.run(engine.discover(row['question'],limit=1))
    write_json(ROOT/'data'/('gap-'+row['id']+'.json'),{'request':dict(row),'result':result})
    with engine.db: engine.db.execute("UPDATE literature_requests SET status='discovered' WHERE id=?",(row['id'],))
    return {'id':row['id'],'candidate_count':len(result['ids'])}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['sync','verify','search','gap','librarian']);p.add_argument('question',nargs='?',default='');args=p.parse_args()
    if args.command=='sync': sync()
    elif args.command=='verify': print(json.dumps(verify_index()))
    elif args.command=='search': print(json.dumps(retrieve(args.question),ensure_ascii=False,indent=2))
    elif args.command=='librarian': print(json.dumps(work_gap()))
    else: print(request_gap(args.question,'local_executor_context_gap'))
