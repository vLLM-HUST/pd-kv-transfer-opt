"""Read vector point coordinates from Wei et al. arXiv:2606.29986v1 p6,
and turn a full-input payload into ideal network requirements.
Original figures are not redistributed; outputs contain our numerical reading.
Usage: python -B hma.py OUT SCRATCH [--fetch]   or   python -B hma.py OUT
"""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from audit import write
sha='73e268a5db9576281484386c66cef491a3518f6e81b46d0ce2230cca9bc4f781'
cfg=[
 (4,36,512,512,.1,60,24,'1cfa9a7208912126459214e8b04321603b3df60c','8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a'),
 (8,36,1024,384,.8,70,27,'b968826d9c46dd6066d109eabc6255188de91218','f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30'),
 (14,40,2048,256,2.,120,8,'40c069824f4251a91eefaf281ebe4c544efd3e18','e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a'),
 (32,64,4096,64,7.,240,1,'9216db5781bf21249d130ec9da846c4624c16137','97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb')]
src='https://arxiv.org/pdf/2606.29986v1'
fmt='https://github.com/tenstorrent/tt-metal/blob/40ff5a35bc28ccece628cb1a640f261c97b5567d/tt_metal/api/tt-metalium/data_formats/data_format.hpp#L122-L130'
hdr=['size','layers','input','output','ttft_s','tpot_ms','reference_rps','config_pin','hash']
def verify(asset,url,h,download):
    if not asset.is_file() and download:
        import requests
        data=requests.get(url,timeout=(10,60));data.raise_for_status()
        assert hashlib.sha256(data.content).hexdigest()==h
        asset.parent.mkdir(parents=True,exist_ok=True)
        with asset.open('xb') as f:f.write(data.content)
    assert asset.is_file() and hashlib.sha256(asset.read_bytes()).hexdigest()==h,(asset.name,url)

def fig(file,out):
    import fitz
    pdf=fitz.open(file)
    p=pdf[5];g=p.get_drawings();rows=[];bars=[]
    assert 'Figure 3.' in p.get_text() and 'Figure 4.' in p.get_text()
    assert len(g)>668
    # Fixed rendered vector paths. Each pair of grey axis ticks calibrates x.
    # Stop at the visible x-domain; do not interpret clipped tails as observations.
    methods=['DistServe-Homo','Sarathi-Hetero','HMA-Serve']
    for col,(k,z,ax0,ax1,p0,p1) in enumerate([(4,(17,33,52),5,7,10,20),(8,(73,92,116),65,67,10,20),(14,(139,151,171),129,131,5,10),(32,(200,209,223),186,188,.2,.4)]):
        x0,x1=[g[i]['rect'].x0 for i in (ax0,ax1)]
        y0,y1=[g[i]['rect'].y0 for i in (13,15)]
        area=g[[1,61,124,182][col]]['rect']
        for method,j in zip(methods,z):
            pts=g[j]['items']
            assert all(t[0]=='l' for t in pts)
            coords=[pts[0][1]]+[t[2] for t in pts]
            for pt in coords:
                if not area.x0<=pt.x<=area.x1:continue
                r=(pt.x-x0)/(x1-x0)*(p1-p0)+p0
                a=(pt.y-y0)/(y1-y0)
                assert abs(r-round(r,2))<.0005 and -.001<=a<=1.001
                rows.append(dict(size=k,method=method,load=round(r,2),fraction=round(a,5),passed=a>=.9,
                     x=pt.x,y=pt.y,path=j))
        for i,method in enumerate(methods):
            ref=g[657+col]['rect'].height
            bar=g[657+4*i+col]['rect']
            bars.append(dict(size=k,method=method,relative_per_cost=round(bar.height/ref,5),height=bar.height))
    t=pd.DataFrame(rows)
    write(t,out,'hma_points')
    write(bars,out,'hma_bars')
    return t
def main(out,root=None,download=False):
    srcdata=[]
    if root:
        file=root/'papers'/'HMAServe.pdf'
        verify(file,src,sha,download)
        x=fig(file,out)
    else:x=pd.read_csv(out/'hma_points.csv')
    tab=[];proof=[]
    for line in cfg:
        k,L,I,O,T,P,R,rev,digest=line
        url=f'https://huggingface.co/Qwen/Qwen3-{k}B/resolve/{rev}/config.json'
        if root:
            f=root/'public'/f'q3-{k}.json'
            verify(f,url,digest,download)
            obj=json.loads(f.read_bytes())
            assert [obj[z] for z in ['num_hidden_layers','num_key_value_heads','head_dim','model_type']]==[L,8,128,'qwen3']
        srcdata.append(dict(**dict(zip(hdr,line)),config=url,article=src,paper_sha=sha,tile_size=fmt))
        y=x[x['size']==k];h=y.query("method=='HMA-Serve' and load==@R").iloc[0]
        assert h.passed
        m=y[y.passed].groupby('method').load.max()
        e=y.query("method=='Sarathi-Hetero' and passed").sort_values('load').iloc[-1]
        # Cross-check same hardware at a rate measured by both, if present.
        set0=y.query("method=='Sarathi-Hetero'")[['load','fraction']].set_index('load')
        set1=y.query("method=='HMA-Serve'")[['load','fraction']].set_index('load')
        trials=set0.join(set1,how='inner',lsuffix='_no',rsuffix='_split')
        good=trials[(trials.fraction_split>=.9)&(trials.fraction_no<.9)]
        for r,b in trials.iterrows():
            proof.append(dict(size=k,rps=r,matched_without=b.fraction_no,matched_split=b.fraction_split,
                            difference=b.fraction_split-b.fraction_no))
        assert len(good)>0
        values=2*L*8*128
        for name,mult in [('optimistic_byte',1),('BFP8_tile',1088/1024),('BF16',2)]:
            n=int(values*I*mult)
            assert n==2*L*8*I//32*4*mult*1024
            assert round(n*8/92.3e9*1e3,2)>0
            z=dict(size=k,fmt=name,N=n,per_token=values*mult,
                ref_rps=R,ref_pass=h.fraction,ref_output_target=O*R,
                rps_latest_split=m['HMA-Serve'],rps_latest_homo=m['DistServe-Homo'],
                rps_latest_no=e.load,pass_no=e.fraction,pass_product_no=e.fraction*e.load,
                transport_Gbps=n*8e-9*R,transport_passing_Gbps=n*8e-9*R*h.fraction,
                local_rate_Gbps=n*8e-9*e.load*e.fraction,ms_at_92=n*8e-6/92.3,
                lowest_passing_split_only=good.index.min(),sustained_Gbps_there=good.index.min()*n*8e-9)
            for a in [1,5,10,20,100]:
                z.update({f'cap_rps_{a}':a/(n*8e-9),f'transfer_s_{a}':n*8e-9/a,
                    f'min_exempt_{a}':max(0,1-a/z['transport_Gbps']),
                    f'serial_over_ttft_{a}':n*8e-9/(a*T)})
            tab.append(z)
    write(srcdata,out,'hma_sources');write(proof,out,'hma_paired');write(tab,out,'hma_network')
    print(pd.DataFrame(tab).query("fmt=='BFP8_tile'").T.round(4).to_string())
    print(pd.DataFrame(proof).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None,'--fetch' in sys.argv)
