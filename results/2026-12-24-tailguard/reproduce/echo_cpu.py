"""Isolate a single interface cost on the local CPU. No model, NPU, traffic or private data.
Schema mirrors the fields used by vLLM a67f6a5dd's completion stream. Does not run
vLLM or claim identical timings. No response body, token vector or prompt text is saved.
python -B echo_cpu.py OUT [repeats=51]  # 51 paired trials at each vector length
"""
from __future__ import annotations
import platform,sys,time,json,random
from pathlib import Path
import pydantic
from pydantic import BaseModel
import numpy as np,pandas as pd
from audit import write
class Choice(BaseModel):
    index:int
    text:str
    logprobs:dict|None=None
    finish_reason:str|None=None
    stop_reason:str|int|None=None
    prompt_token_ids:list[int]|None=None
    token_ids:list[int]|None=None
class Stream(BaseModel):
    id:str
    object:str="text_completion"
    created:int
    model:str
    choices:list[Choice]
    usage:dict|None=None
    system_fingerprint:str|None=None

def run(n,L,send):
    tick=time.perf_counter_ns
    start=tick()
    args=dict(index=0,text='x',logprobs=None,finish_reason=None,stop_reason=None,token_ids=[298])
    if send:args['prompt_token_ids']=L
    choice=Choice(**args)
    response=Stream(id='cmpl-example',object='text_completion',created=1798000000,
         model='synthetic',choices=[choice])
    built=tick()
    b=('data: '+response.model_dump_json(exclude_unset=True)+'\n\n').encode()
    encoded=tick()
    message=json.loads(b[6:])
    item=message['choices'][0]['token_ids']
    stamp=tick()
    assert item==[298]
    assert len(message['choices'][0].get('prompt_token_ids',[]))==(n if send else 0)
    return dict(validate=(built-start)/1e6,encode=(encoded-built)/1e6,read=(stamp-encoded)/1e6,
           cpu=(stamp-start)/1e6,bytes=len(b))

def main(out,repeats):
    rng=np.random.default_rng(216)
    # Uniform, valid-range integers solely to stress the numeric array. Not a tokenizer or a real prompt.
    ids=rng.integers(0,248000,126052).tolist()
    lengths=[2048,8192,32768,65536,98304,126052]
    rows=[];order=random.Random(216)
    for rep in range(-3,repeats):
        order.shuffle(lengths)
        for n in lengths:
            L=ids[:n]
            pair=[True,False];order.shuffle(pair)
            for i,flag in enumerate(pair):
                result=run(n,L,flag)
                if rep>=0:rows.append(dict(length=n,trial=rep,echo=int(flag),run_first=int(i==0),**result))
    q=pd.DataFrame(rows)
    pairs=q[q.echo==1].merge(q[q.echo==0],on=['length','trial'],suffixes=('','_no'),validate='1:1')
    results=[]
    for n,g in pairs.groupby('length'):
        row=dict(length=n,n=len(g),python=platform.python_version(),system=platform.system(),pydantic=pydantic.__version__,
                 bytes=g.bytes.iat[0],no_bytes=g.bytes_no.iat[0])
        for m in ['cpu','validate','encode','read']:
            row[m+'_yes']=g[m].median()
            row[m+'_no']=g[m+'_no'].median()
            d=g[m]-g[m+'_no']
            for h in [10,50,90]:row[m+'_extra'+str(h)]=np.percentile(d,h)
            row[m+'_more']=sum(d>0)
        results.append(row)
    write(q,out,'echo_cpu_raw')
    write(results,out,'echo_cpu')
    print(pd.DataFrame(results).round(3).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 51)
