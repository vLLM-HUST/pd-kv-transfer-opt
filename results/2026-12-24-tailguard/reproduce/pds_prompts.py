"""Recreate the synthetic Qwen3 prompts with vLLM 74295e3bd's sampling rules.
Independent implementation. No raw prompts or token IDs are written.
Run python -B pds_prompts.py WORK OUT [optional path to pinned wheels].
WORK/pds_tok/tokenizer.json comes from Qwen/Qwen3-8B at b968826d9c46dd6066d109eabc6255188de91218.
"""
from pathlib import Path
import csv,hashlib,sys
if len(sys.argv)>3:sys.path.insert(0,sys.argv[3])
import numpy as np,tokenizers
def generate(tok,length,output,n,seed=0):
    vocab=tok.get_vocab_size(with_added_tokens=False)
    assert vocab==151643 and min(tok.get_added_tokens_decoder())==vocab
    # input/output lengths are deterministic when range_ratio is zero
    rng=np.random.default_rng(seed)
    for a in (length,output):
        assert np.all(rng.integers(a,a+1,size=n)==a)
    offsets=rng.integers(0,vocab,size=n)
    for i,off in enumerate(offsets):
        ids=((np.arange(length)+i+off)%vocab).tolist()
        for tries in range(11):
            rendered=tok.decode(ids,skip_special_tokens=False)
            ids=tok.encode(rendered,add_special_tokens=False).ids
            if len(ids)==length or tries==10:break
            if len(ids)>length: ids=ids[:length]
            else:ids=ids+rng.integers(0,vocab,size=length-len(ids)).tolist()
        assert len(ids)==length,(length,i,len(ids))
        yield np.asarray(ids,dtype='<u4')
def common(x,y):
    n=min(len(x),len(y));d=np.flatnonzero(x[:n]!=y[:n])
    return n if not len(d) else int(d[0])
def main(path,out):
    file=path/'pds_tok/tokenizer.json'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tok=tokenizers.Tokenizer.from_file(str(file))
    print('numpy',np.__version__,'tokenizers',tokenizers.__version__)
    bank=[];rows=[]
    for dataset,length,y,pairs in [('decode',256,1024,[(1,32),(4,48),(16,64),(32,96),(64,128)]),
                    ('balanced',1024,512,[(1,32),(4,48),(16,64),(32,96)]),
                    ('rag',8192,128,[(1,32),(4,48),(8,48),(16,64)])]:
        prev=[]
        for c,n in pairs:
            u=list(generate(tok,length,y,n))
            assert len(set(x.tobytes() for x in u))==n
            t=[]
            # Compare all prior macro cells. The unmeasured application request
            # sent before each cell by upstream serve.py is purposefully excluded.
            first={int(a[0]):[] for a in bank}
            for a in bank:first[int(a[0])].append(a)
            for i,b in enumerate(u):
                v=max([common(a,b) for a in first.get(int(b[0]),[])]+[0])
                m=common(prev[i],b) if i<len(prev) else 0
                d=dict(group=dataset,concurrency=c,n=n,position=i+1,depth=length,
                    hash_ids=hashlib.sha256(b.tobytes()).hexdigest(),previous_slot_lcp=m,prior_macro_lcp=v)
                rows.append(d);t.append(v)
            print(dataset,c,'from previous cell',sum(q['previous_slot_lcp']==length for q in rows[-n:]),'all',np.unique(t,return_counts=True))
            bank+=u;prev=u
    with open(out/'pds_prompts.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
