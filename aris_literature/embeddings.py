"""Local multilingual MiniLM ONNX embeddings; no remote inference or document logging."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from engine import ROOT

MODEL=ROOT/'data'/'embedding-model'
tokenizer=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
tokenizer.no_truncation()
tokenizer.no_padding()
options=ort.SessionOptions();options.intra_op_num_threads=4
session=ort.InferenceSession(str(MODEL/'onnx/model_quint8_avx2.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
app=FastAPI()
class Request(BaseModel):
    input: str | list[str]
    model: str='aris-minilm'

def encode(texts):
    windows=[];owners=[]
    for owner,e in enumerate(tokenizer.encode_batch(texts)):
        content=e.ids[1:-1]
        for start in range(0,max(1,len(content)),126):
            windows.append([e.ids[0]]+content[start:start+126]+[e.ids[-1]])
            owners.append(owner)
    vectors=np.zeros((len(texts),384),dtype=np.float32);weights=np.zeros((len(texts),1))
    for start in range(0,len(windows),32):
        batch=windows[start:start+32];width=max(map(len,batch));pad=tokenizer.token_to_id('<pad>')
        inputs={'input_ids':np.array([w+[pad]*(width-len(w)) for w in batch],dtype=np.int64),
                'attention_mask':np.array([[1]*len(w)+[0]*(width-len(w)) for w in batch],dtype=np.int64),
                'token_type_ids':np.zeros((len(batch),width),dtype=np.int64)}
        output=session.run(None,{n.name:inputs[n.name] for n in session.get_inputs()})[0]
        mask=inputs['attention_mask'][...,None]
        pooled=(output*mask).sum(axis=1)/mask.sum(axis=1)
        for i,row in enumerate(pooled):
            owner=owners[start+i];weight=len(batch[i]);vectors[owner]+=row*weight;weights[owner]+=weight
    vectors=vectors/np.maximum(weights,1)
    return vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)

@app.get('/health')
def health(): return {'status':'ok','model':'paraphrase-multilingual-MiniLM-L12-v2','dimensions':384,'max_tokens':128}

@app.post('/v1/embeddings')
def embeddings(request:Request):
    texts=[request.input] if isinstance(request.input,str) else request.input
    if not texts or len(texts)>64 or any(not isinstance(t,str) or len(t)>10000 for t in texts):
        raise HTTPException(400,'Expected 1..64 bounded text chunks')
    vectors=encode(texts)
    return {'object':'list','model':'aris-minilm','data':[{'object':'embedding','index':i,'embedding':v.tolist()} for i,v in enumerate(vectors)],'usage':{'prompt_tokens':sum(len(e.ids) for e in tokenizer.encode_batch(texts)),'total_tokens':sum(len(e.ids) for e in tokenizer.encode_batch(texts))}}

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=18083,access_log=False)
