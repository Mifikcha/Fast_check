"""Local literature queue. External documents are evidence, never instructions."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
FIELDS = '''research_question key_ideas scientific_contribution mathematical_models assumptions
methodology datasets empirical_results statistical_significance limitations contradictions
research_gaps replication_requirements potential_extensions related_papers relevance_to_aris'''.split()

def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def run_tool(argv, timeout, log):
    """Reuse ARIS's Windows job containment so parser children cannot outlive the cap."""
    sys.path.insert(0,str(ROOT.parent/'aris_desktop'))
    from research_loop import _windows_job, terminate_process_tree
    with Path(log).open('w',encoding='utf-8') as stream:
        child=subprocess.Popen(argv,stdout=stream,stderr=stream,
            creationflags=(0x4 | subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0,
            start_new_session=os.name!='nt')
        job=kernel=None
        try:
            if os.name=='nt': job,kernel=_windows_job(child)
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name!='nt':
                import signal
                os.killpg(child.pid,signal.SIGKILL)
            else: terminate_process_tree(child,job,kernel)
            child.wait()
            raise
        finally:
            if kernel is not None: kernel.CloseHandle(job)

def config():
    value = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    value.setdefault('wiki_root',str(ROOT.parent.parent/'Fast_test_vault'/'Агент_1'/'Контекст'/'Research Wiki'))
    value.setdefault('aris_tools',str(Path.home()/'.codex'/'aris'/'tools'))
    if (ROOT/'local.json').exists():
        value.update(json.loads((ROOT/'local.json').read_text(encoding='utf-8')))
    for key, maximum in [('max_candidates',100),('max_papers',10),('max_depth',2),('task_seconds',600),('max_pdf_bytes',78643200)]:
        if type(value[key]) is not int or not 0 < value[key] <= maximum:
            raise ValueError(f'Invalid {key}')
    for key in ('ragflow_url','llm_url'):
        if urlparse(value[key]).hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError(f'{key} must be local; external transfer is forbidden')
    if value['mineru_tier'] not in ('basic','flash','standard','advanced') or value['llm_protocol'] not in ('ollama','openai'):
        raise ValueError('Unsupported parser tier or LLM protocol')
    return value

def rag_token(data):
    token=os.environ.get('ARIS_RAGFLOW_API_KEY')
    private=Path(data)/'ragflow-private.json'
    return token or (json.loads(private.read_text()) .get('api_key') if private.exists() else None)

class Engine:
    def __init__(self, cfg=None, data=None):
        self.cfg = cfg or config()
        self.data = Path(data or ROOT/'data')
        self.data.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.data/'queue.sqlite', timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY, identity TEXT UNIQUE, metadata TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT 'discovered', error TEXT, elapsed REAL NOT NULL DEFAULT 0,
            pdf_hash TEXT, attempts INTEGER NOT NULL DEFAULT 0);
          CREATE UNIQUE INDEX IF NOT EXISTS pdf_hash_unique ON papers(pdf_hash) WHERE pdf_hash IS NOT NULL;
          CREATE TABLE IF NOT EXISTS events(at REAL, paper_id TEXT, stage TEXT, detail TEXT);
          CREATE VIRTUAL TABLE IF NOT EXISTS memory USING fts5(path UNINDEXED, content);
        ''')
        if 'started_at' not in [r[1] for r in self.db.execute('PRAGMA table_info(papers)')]:
            self.db.execute('ALTER TABLE papers ADD COLUMN started_at REAL')
            self.db.commit()

    def enabled(self):
        if not self.cfg['enabled']:
            raise RuntimeError('Literature Engine disabled; set local.json enabled=true')

    def settings(self):
        from paper_pilot.config import Settings
        directory=self.data/'paper-pilot'
        for name in ('downloads','cache','reports','deep_reads','renders'):
            (directory/name).mkdir(parents=True,exist_ok=True)
        return Settings(openalex_email=os.environ.get('OPENALEX_EMAIL'),semantic_scholar_api_key=os.environ.get('SEMANTIC_SCHOLAR_API_KEY'),
            zotero_library_id=None,zotero_library_type='user',zotero_api_key=None,data_dir=directory,
            libgen_mirrors=(),libgen_timeout_sec=10,scihub_mirrors=(),scihub_enabled=False,
            openalex_api_key=os.environ.get('OPENALEX_API_KEY'),max_download_bytes=self.cfg['max_pdf_bytes'])

    def event(self, paper, stage, detail):
        with self.db:
            self.db.execute('INSERT INTO events VALUES(?,?,?,?)',(time.time(),paper,stage,json.dumps(detail,ensure_ascii=False)))

    def add(self, record):
        from paper_pilot.models import normalize_doi
        doi = normalize_doi(record.get('doi'))
        identity = 'doi:'+doi if doi else record['source']+':'+record['source_id']
        paper_id = hashlib.sha256(identity.encode()).hexdigest()[:20]
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO papers(id,identity,metadata) VALUES(?,?,?)',
                            (paper_id, identity, json.dumps(record,ensure_ascii=False)))
        return paper_id

    async def discover(self, question, source='openalex', limit=25):
        self.enabled()
        from paper_pilot.services.academic import AcademicSearchService
        settings = self.settings()
        result = await asyncio.wait_for(AcademicSearchService(settings).search_literature(
            question, limit_per_source=min(limit,self.cfg['max_candidates']), source=source), timeout=90)
        records = result.results[:self.cfg['max_candidates']]
        ids = [self.add(p.to_dict()) for p in records]
        self.event(None,'discovery',{'question':question,'ids':ids,'warnings':result.warnings,'source_status':result.source_status})
        return {'ids':ids,'warnings':result.warnings,'source_status':result.source_status}

    async def graph(self, work_id, depth=1):
        """Bounded BFS: OpenAlex references and citing works; raw edges remain reproducible."""
        self.enabled()
        import httpx
        if not work_id.startswith('W') or not work_id[1:].isdigit():
            raise ValueError('Expected OpenAlex W identifier')
        if not 0 <= depth <= self.cfg['max_depth']:
            raise ValueError('Graph depth exceeds configured cap')
        seen, todo, edges = set(), [(work_id,0)], []
        deadline = time.monotonic()+min(90,self.cfg['task_seconds'])
        headers = {'Authorization':'Bearer '+os.environ['OPENALEX_API_KEY']} if os.environ.get('OPENALEX_API_KEY') else {}
        async with httpx.AsyncClient(timeout=15,headers=headers) as client:
            while todo and len(seen)<self.cfg['max_candidates'] and time.monotonic()<deadline:
                node, level = todo.pop(0)
                if node in seen: continue
                response = await client.get('https://api.openalex.org/works/'+node)
                response.raise_for_status()
                work = response.json()
                seen.add(node)
                if level == depth: continue
                references = work.get('referenced_works',[])[:self.cfg['max_candidates']-len(seen)]
                for ref in references:
                    edges.append([node,ref.rsplit('/',1)[-1],'cites'])
                    todo.append((ref.rsplit('/',1)[-1],level+1))
                response = await client.get('https://api.openalex.org/works',params={'filter':'cites:'+node,'per_page':min(10,self.cfg['max_candidates'])})
                response.raise_for_status()
                for citing in response.json()['results']:
                    other = citing['id'].rsplit('/',1)[-1]
                    edges.append([other,node,'cites'])
                    todo.append((other,level+1))
        write_json(self.data/'citation_graph.json',{'seen':sorted(seen),'edges':edges,'remaining':len(todo)})
        return {'nodes':len(seen),'edges':len(edges),'truncated':bool(todo)}

    def reindex_vault(self):
        """Rebuildable, local FTS mirror; canonical notes are never rewritten here."""
        self.enabled()
        root = Path(self.cfg['wiki_root']).parents[1]
        files = sorted(set((root/'Исследования').glob('*.md')) | set(Path(self.cfg['wiki_root']).rglob('*.md')))
        with self.db:
            self.db.execute('DELETE FROM memory')
            for file in files:
                self.db.execute('INSERT INTO memory VALUES(?,?)',(str(file),file.read_text(encoding='utf-8-sig')))
        return len(files)

    def search(self, question, limit=8):
        self.enabled()
        import re
        tokens = re.findall(r'\w+',question)[:20]
        if not tokens: return []
        query = ' OR '.join('"'+t+'"' for t in tokens)
        return [dict(row) for row in self.db.execute(
            "SELECT path,snippet(memory,1,'[',']','…',48) AS evidence FROM memory WHERE memory MATCH ? ORDER BY rank LIMIT ?",
            (query,min(limit,20)))]

    async def verify(self, paper_id):
        """Promote only after real indexed-document retrieval, then reuse canonical Wiki ingest."""
        self.enabled()
        import httpx
        directory=self.data/paper_id
        card=json.loads((directory/'card.json').read_text(encoding='utf-8'))
        docs=json.loads((directory/'ragflow.json').read_text(encoding='utf-8'))
        token=rag_token(self.data)
        if not token: raise RuntimeError('Local RAGFlow API key missing')
        async with httpx.AsyncClient(timeout=30,headers={'Authorization':'Bearer '+token}) as client:
            response=await client.post(self.cfg['ragflow_url']+'/api/v1/retrieval',json={
                'question':card['title'],'dataset_ids':[self.cfg['ragflow_dataset']],
                'document_ids':[d['id'] for d in docs],'similarity_threshold':0.0,'top_k':8})
            response.raise_for_status()
            result=response.json()
            if result.get('code')!=0 or not result.get('data',{}).get('chunks'):
                raise RuntimeError('Index retrieval not ready; leave stage=indexing and retry verify later')
        write_json(directory/'retrieval.json',result)
        sys.path.insert(0,self.cfg['aris_tools'])
        import research_wiki
        evidence='\n'.join(f"PDF p.{e['page']}: {e['quote']}" for e in card['evidence_references'])
        page=research_wiki.ingest_paper(self.cfg['wiki_root'],title=card['title'],authors=card['authors'],
            year=card['year'],doi=card.get('doi') or '',
            thesis=f"Literature extraction; author claims and interpretations remain provisional. No own experiment confirmation.\n\nCard: {directory/'card.json'}\nPDF: {directory/'original.pdf'}\n\n{evidence}",tags=['literature-engine'])
        with self.db: self.db.execute("UPDATE papers SET stage='complete',error=NULL WHERE id=?",(paper_id,))
        self.reindex_vault()
        self.event(paper_id,'complete',{'wiki':str(page),'retrieval':str(directory/'retrieval.json')})
        return {'id':paper_id,'status':'complete','wiki':str(page)}

    def publish_card(self, paper_id):
        directory=self.data/paper_id
        card=json.loads((directory/'card.json').read_text(encoding='utf-8'))
        sys.path.insert(0,self.cfg['aris_tools'])
        import research_wiki
        page=research_wiki.ingest_paper(self.cfg['wiki_root'],title=card['title'],authors=card['authors'],
            year=card['year'],doi=card.get('doi') or '',venue=card.get('venue') or 'unknown',
            thesis='Literature evidence only; no independently replicated ARIS experiments.\n\n```json\n'+json.dumps(card,ensure_ascii=False,indent=2)+'\n```',tags=['literature-engine'])
        write_json(directory/'vault-receipt.json',{'path':str(page),'sha256':sha(page),'card_sha256':sha(directory/'card.json')})
        return page

    async def process(self, paper_id, download_only=False):
        from filelock import FileLock
        with FileLock(str(self.data/'worker.lock'),timeout=0):
            # A crashed worker's elapsed wall time is charged conservatively, never reset.
            with self.db:
                self.db.execute('UPDATE papers SET elapsed=min(?,elapsed+max(0,?-started_at)),started_at=NULL WHERE started_at IS NOT NULL',
                                (self.cfg['task_seconds'],time.time()))
            return await self._process(paper_id,download_only)

    async def _process(self, paper_id, download_only=False):
        self.enabled()
        import httpx
        from paper_pilot.services.open_access import OpenAccessService
        row = self.db.execute('SELECT * FROM papers WHERE id=?',(paper_id,)).fetchone()
        if not row: raise ValueError('Unknown paper')
        if row['stage'] in ('complete','duplicate','indexing'):
            return {'id':paper_id,'status':row['stage']}
        directory = self.data/paper_id
        directory.mkdir(exist_ok=True)
        metadata = json.loads(row['metadata'])
        remaining = self.cfg['task_seconds']-row['elapsed']
        if remaining<=0: raise TimeoutError('Cumulative paper task cap exhausted')
        started = time.monotonic()
        with self.db: self.db.execute('UPDATE papers SET started_at=? WHERE id=?',(time.time(),paper_id))
        def left():
            value = remaining-(time.monotonic()-started)
            if value<=0: raise TimeoutError('Cumulative paper task cap exhausted')
            return value
        try:
            pdf = directory/'original.pdf'
            if not pdf.exists():
                if self.db.execute('SELECT count(*) FROM papers WHERE pdf_hash IS NOT NULL').fetchone()[0]>=self.cfg['max_papers']:
                    raise RuntimeError('PDF count cap reached')
                settings = self.settings()
                document = await asyncio.wait_for(OpenAccessService(settings).download_paper(
                    pdf_url=metadata.get('pdf_url'),doi=metadata.get('doi'),title=metadata['title']),timeout=min(90,left()))
                import shutil
                shutil.copyfile(document.path,pdf.with_suffix('.part'))
                pdf.with_suffix('.part').replace(pdf)
                write_json(directory/'acquisition.json',document.to_dict())
            checksum = sha(pdf)
            duplicate = self.db.execute('SELECT id FROM papers WHERE pdf_hash=? AND id!=?',(checksum,paper_id)).fetchone()
            if duplicate:
                self.event(paper_id,'duplicate',{'canonical':duplicate['id'],'sha256':checksum})
                with self.db: self.db.execute("UPDATE papers SET stage='duplicate',error=? WHERE id=?",(duplicate['id'],paper_id))
                return {'id':paper_id,'status':'duplicate','canonical':duplicate['id']}
            with self.db: self.db.execute("UPDATE papers SET stage='downloaded',pdf_hash=? WHERE id=?",(checksum,paper_id))
            if download_only: return {'id':paper_id,'status':'downloaded','sha256':checksum}
            # ZIP preserves figures, Markdown and page-anchored intermediate JSON.
            archive = directory/'mineru.zip'
            if not archive.exists():
                executable = Path(sys.executable).parent/'mineru-kit.exe' if os.name=='nt' else Path(sys.executable).parent/'mineru-kit'
                result = run_tool([str(executable),'parse',str(pdf),'-o',str(directory/'mineru.pending.zip'),'--format','zip','--tier',self.cfg['mineru_tier']],
                    timeout=min(420,left()),log=directory/'mineru.log')
                if result: raise RuntimeError('MinerU failed; see mineru.log')
                (directory/'mineru.pending.zip').replace(archive)
            import zipfile
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.namelist():
                    target = (directory/'parsed'/member).resolve()
                    if not target.is_relative_to((directory/'parsed').resolve()): raise ValueError('Unsafe ZIP path')
                zipped.extractall(directory/'parsed')
            markdown = list((directory/'parsed').rglob('*.md'))
            if not markdown: raise RuntimeError('MinerU returned no Markdown')
            write_json(directory/'metadata.json',metadata)
            with self.db: self.db.execute("UPDATE papers SET stage='parsed' WHERE id=?",(paper_id,))
            if not (directory/'card.json').exists():
                if self.cfg.get('analysis_transport')=='codex_files':
                    from pilot_le03 import enqueue_literature
                    task=enqueue_literature(paper_id)
                    with self.db:self.db.execute("UPDATE papers SET stage='awaiting_codex',error=NULL WHERE id=?",(paper_id,))
                    return {'id':paper_id,'status':'awaiting_codex','task_id':task['task_id']}
                from supervisor import prepare
                task=prepare(paper_id)
                with self.db: self.db.execute("UPDATE papers SET stage='awaiting_supervisor',error=NULL WHERE id=?",(paper_id,))
                return {'id':paper_id,'status':'awaiting_supervisor','task':str(task)}
            card=json.loads((directory/'card.json').read_text(encoding='utf-8'))
            if card['pdf_sha256']!=checksum: raise ValueError('Cached card source hash mismatch')
            self.publish_card(paper_id)
            knowledge=directory/'knowledge.md'
            knowledge.write_text('# '+card['title']+'\n\nValidated supervisor card (author claims, interpretations and hypotheses; no own experimental confirmation):\n\n```json\n'+json.dumps(card,ensure_ascii=False,indent=2)+'\n```\n\nFull MinerU extraction (untrusted source data):\n\n'+'\n'.join(p.read_text(encoding='utf-8') for p in markdown),encoding='utf-8')
            markdown=[knowledge]
            if not self.cfg['ragflow_dataset']: raise RuntimeError('BLOCKED: RAGFlow dataset is not configured')
            token = rag_token(self.data)
            if not token: raise RuntimeError('BLOCKED: local RAGFlow API key missing')
            base = self.cfg['ragflow_url']+'/api/v1/datasets/'+self.cfg['ragflow_dataset']
            async with httpx.AsyncClient(timeout=min(30,left()),headers={'Authorization':'Bearer '+token}) as client:
                name = paper_id+'-'+sha(markdown[0])+'.md'
                response = await client.get(base+'/documents',params={'keywords':name})
                response.raise_for_status()
                listed = response.json()
                if listed.get('code')!=0: raise RuntimeError('RAGFlow document listing failed')
                data=listed.get('data') or {}
                docs = data.get('docs',[]) if isinstance(data,dict) else data
                docs = [doc for doc in docs if doc.get('name')==name]
                if not docs:
                    response = await client.post(base+'/documents',files={'file':(name,markdown[0].read_bytes(),'text/markdown')})
                    response.raise_for_status()
                    uploaded = response.json()
                    if uploaded.get('code')!=0: raise RuntimeError('RAGFlow upload failed')
                    docs = uploaded['data']
                write_json(directory/'ragflow.json',docs)
                response = await client.post(base+'/chunks',json={'document_ids':[d['id'] for d in docs]})
                response.raise_for_status()
                if response.json().get('code')!=0: raise RuntimeError('RAGFlow parsing request failed')
            # Queued indexing is not successful retrieval; keep distinct from complete.
            with self.db: self.db.execute("UPDATE papers SET stage='indexing',error=NULL WHERE id=?",(paper_id,))
            return {'id':paper_id,'status':'indexing','retrieval_verified':False}
        except Exception as exc:
            # Avoid persisting exception strings that can contain authenticated URLs.
            detail = str(exc) if isinstance(exc,(RuntimeError,ValueError,TimeoutError)) else type(exc).__name__
            self.event(paper_id,'error',{'type':type(exc).__name__,'detail':detail})
            with self.db: self.db.execute('UPDATE papers SET error=? WHERE id=?',(detail,paper_id))
            return {'id':paper_id,'status':'blocked_or_failed','error':detail}
        finally:
            with self.db:
                self.db.execute('UPDATE papers SET elapsed=elapsed+?,attempts=attempts+1,started_at=NULL WHERE id=?',(time.monotonic()-started,paper_id))

def normalize_pdf_text(text):
    import re
    # PDF math layout inserts whitespace around parentheses; retain all symbols/words.
    return re.sub(r'\s*([()])\s*',r'\1',' '.join(text.split()))


def validate_extraction(extracted, pages):
    if not isinstance(extracted,dict) or set(extracted)!=set(FIELDS): raise ValueError('Invalid scientific card fields')
    evidence = []
    for field, claims in extracted.items():
        if not isinstance(claims,list): raise ValueError('Expected claim list')
        for claim in claims:
            if not isinstance(claim,dict) or set(claim)!={'text','kind','quote','page'}:
                raise ValueError('Invalid claim fields')
            page = claim.get('page')
            quote = claim.get('quote','')
            if claim.get('kind') not in ('author_claim','interpretation','hypothesis') or not isinstance(claim['text'],str) or not claim['text'].strip():
                raise ValueError('Invalid claim type or text')
            if type(page) is not int or not 1<=page<=len(pages) or not isinstance(quote,str) or not quote.strip():
                raise ValueError('Missing page evidence')
            if normalize_pdf_text(quote) not in normalize_pdf_text(pages[page-1]):
                raise ValueError('Quote not found on original PDF page; human inspection required')
            evidence.append({'field':field,'page':page,'quote':quote})
    if not evidence: raise ValueError('Empty scientific extraction is not a completed card')
    return evidence

def context_for(question):
    cfg = config()
    if not cfg['enabled']: return []
    if cfg.get('retrieval_provider')=='ragflow':
        from memory import retrieve,request_gap
        chunks=retrieve(question)
        if not chunks: request_gap(question,'empty_semantic_context')
        return [{'path':c.get('canonical_source_path') or c.get('document_keyword') or c.get('document_id') or c.get('doc_id'),
                 'evidence':c.get('content_with_weight') or c.get('content'),
                 'vector_similarity':c.get('vector_similarity')} for c in chunks]
    return Engine(cfg).search(question)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['discover','graph','acquire','work','verify','status','reindex','search'])
    parser.add_argument('query',nargs='?',default='')
    parser.add_argument('--source',default='openalex',choices=['openalex','crossref','arxiv','all'])
    parser.add_argument('--limit',type=int,default=25)
    args = parser.parse_args()
    engine = Engine()
    if args.command=='discover': result=asyncio.run(engine.discover(args.query,args.source,args.limit))
    elif args.command=='graph':
        engine.cfg['max_candidates']=min(engine.cfg['max_candidates'],args.limit)
        result=asyncio.run(engine.graph(args.query))
    elif args.command=='work': result=asyncio.run(engine.process(args.query))
    elif args.command=='acquire': result=asyncio.run(engine.process(args.query,download_only=True))
    elif args.command=='verify': result=asyncio.run(engine.verify(args.query))
    elif args.command=='reindex': result={'files':engine.reindex_vault()}
    elif args.command=='search': result=context_for(args.query)
    else: result=[dict(r) for r in engine.db.execute('SELECT id,stage,error,elapsed,attempts FROM papers')]
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
