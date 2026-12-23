"""Verify redrawn data from Wu et al. arXiv:2612.15798v1 p.24, Table 8(b).
python -B quetta.py OUT [path/to/QuettaSim.pdf]
No assumption about TTFT/TPOT correlation, tail or unseen individual requests.
"""
import sys,re,hashlib
from pathlib import Path
import numpy as np, pandas as pd
from audit import write
RAW=[
# sessions, deployment, measured rate TTFT TPOT, simulated rate TTFT TPOT
(96,'B',789,837,68.3,768,911,70.3),
(192,'B',1109,888,101.4,1058,955,104.6),
(96,'E',682,847,80.2,713,903,80.1),
(192,'E',980,909,118.9,995,940,119.9),
(96,'C',585,1255,92.2,588,1123,98.5),
(192,'C',875,1625,123.9,822,1242,146.6),
(96,'D',848,1820,58.9,768,1213,64.2),
(192,'D',1293,2860,81.2,1159,1702,96.6)]
def check(pdf):
    import fitz
    doc=fitz.open(pdf)
    assert '2612.15798v1' in doc[0].get_text()
    t=' '.join(doc[23].get_text().split()).split('12 nodes with 96 GPUs, measured / simulated')[1].split('Table 9:')[0]
    pat=r'(96|192) (\d+) / (\d+) \([−+][.\d]+%\) (\d+) / (\d+) \([−+][.\d]+%\) ([.\d]+) / ([.\d]+) \('
    measured=[list(map(float,values)) for values in re.findall(pat,t.replace(',',''))]
    copied=[[n,a,d,b,e,c,f] for n,k,a,b,c,d,e,f in RAW]
    assert measured==copied
    print(pdf.name,len(measured),'rows verified',hashlib.sha256(pdf.read_bytes()).hexdigest())
def choose(g,first,post,prefix):
    t=g[(g[prefix+'ttft']<=first)&(g[prefix+'tpot']<=post)]
    return ''.join(sorted(t[t[prefix+'rate']==t[prefix+'rate'].max()].arch)) or '-'
def main(out,pdf=None):
    if pdf:check(pdf)
    rows=[];grid=[]
    for n in (96,192):
        g=pd.DataFrame([r for r in RAW if r[0]==n],columns=['sessions','arch','rate','ttft','tpot','sim_rate','sim_ttft','sim_tpot'])
        b=g[g.arch=='B'].iloc[0]
        for key in ['rate','ttft','tpot']:
            g['vs_b_'+key+'_pct']=100*(g[key]/b[key]-1)
            g['sim_err_'+key+'_pct']=100*(g['sim_'+key]/g[key]-1)
        g['vs_b_ttft_extra_ms']=g.ttft-b.ttft
        rows.append(g)
        for ft in sorted({0,1000,1500,2000,3000,5000,*g.ttft,*g.sim_ttft}):
            for pt in sorted({0,60,80,100,120,150,200,*g.tpot,*g.sim_tpot}):
                m=choose(g,ft,pt,'');s=choose(g,ft,pt,'sim_')
                grid.append(dict(sessions=n,first_median_ms=ft,post_median_ms=pt,measured_best=m,sim_best=s,
                    sim_invalid=''.join(k for k in s if k!='-' and ((g.arch==k)&((g.ttft>ft)|(g.tpot>pt))).any()) or '-'))
    r=pd.concat(rows);z=pd.DataFrame(grid)
    assert z.query('sessions==192 and first_median_ms==2000 and post_median_ms==120').measured_best.iat[0]=='B'
    assert z.query('sessions==192 and first_median_ms==2000 and post_median_ms==120').sim_best.iat[0]=='D'
    write(r,out,'quetta_96gpu')
    write(z,out,'quetta_thresholds')
    print(r.round(3).to_string(index=False))
    print(z.query('first_median_ms==2000 and post_median_ms==120'))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
