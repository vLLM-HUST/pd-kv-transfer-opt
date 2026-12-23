"""Build two aligned stream rasters for one illustrative timed record.
To rebuild the plot without public archives, pass just OUT. Input event table is saved.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import write
from tcp_series import read

def sample(src,out):
    a=pd.read_csv(out/'tcp_azure_requests.csv')
    e=pd.read_csv(out/'tcp_case_gaps.csv')
    sel=np.sort(e.pos.unique()).tolist()
    data=[]
    for name in ['26_B3','26_1P2D']:
        for i,run in enumerate(sorted(a[a.config==name].run.unique())):
            b=read(src,run)
            for pos in [127,*sel]:
                t=b['start'][pos]-b['start'][127]
                first=t+b['ttft'][pos]
                lo,hi=b['indptr'][pos:pos+2]
                tm=first+np.r_[0,b['gaps'][lo:hi].cumsum()]
                assert len(tm)==b['outlen'][pos]
                for j,time in enumerate(tm):
                    if -95<=time<=311:
                        data.append(dict(path=name,run=run,repeat=i+1,pos=pos,token=j+1,stamp=time))
    write(data,out,'tcp_raster')

def plot(out):
    from playwright.sync_api import sync_playwright
    data=pd.read_csv(out/'tcp_raster.csv');d=data[data['repeat']==1]
    f='''<svg xmlns="http://www.w3.org/2000/svg" width="980" height="700" viewBox="0 0 980 700" role="img">
    <title>同一条输入前后的九路输出。原始客户端事件时间，三副本及 1P2D。</title>
    <style>text{font-family:Arial,"Microsoft YaHei","Noto Sans SC",sans-serif;fill:#142c40}.dl{fill:#5a6d7d}.gn{fill:#147564}.rd{fill:#b54b20}.small{font-size:13px}</style>
    <rect x="0" y="0" width="980" height="700" fill="#ffffff"/>
    <text x="28" y="39" font-size="24" font-weight="700">同一个长输入抵达前后，九条流的输出节奏</text>
    <text x="28" y="67" class="dl" font-size="15">每条短竖线表示客户端收到一次输出。0 毫秒为第 128 条请求发出，输入长度 4,107。</text>
    '''
    def X(t):return 255+2.07*t
    def ln(x1,y1,x2,y2,c,w=1):
        return f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{c}" stroke-width="{w}"/>'
    for ix,(cfg,name) in enumerate([('26_B3','三个完整副本'),('26_1P2D','一个输入实例、两个生成实例')]):
        Y=130+ix*259
        r=d[d.path==cfg]
        s=r[(r.pos==127)&(r.token==1)].stamp.item()
        f+=f'<text x="28" y="{Y-24}" font-size="18" font-weight="700">{name}</text>'
        f+=f'<text x="930" text-anchor="end" y="{Y-24}" class="gn" font-size="16" font-weight="bold">新请求首字　{s:.2f} ms</text>'
        if ix==0:
            e=pd.read_csv(out/'tcp_case_gaps.csv');e=e[e['repeat']==1]
            m=pd.read_csv(out/'tcp_azure_requests.csv')
            start=m[(m.run==r.run.iloc[0])&(m.pos==127)].a.item()
            for g in [1,2]:
                z=e[e.burst==g];lo=z.start.max()-start;hi=z.end.min()-start
                f+=f'<rect x="{X(lo)}" y="{Y+14}" width="{X(hi)-X(lo)}" height="168" fill="#fbe6da"/>'
                f+=f'<text x="{X((hi+lo)/2)}" y="{Y-24}" text-anchor="middle" class="rd" font-size="14">{round(z.gap.median())} ms</text>'
        for t in [-80,-40,0,40,80,120,160,200,240,280,320]:
            f+=ln(X(t),Y-11,X(t),Y+187,'#67798b' if t==0 else '#e0e6ea',1.6 if t==0 else 1)
            f+=f'<text x="{X(t)}" y="{Y+209}" text-anchor="middle" class="dl small">{t}</text>'
        f+=f'<text x="959" text-anchor="end" y="{Y+209}" class="dl small">ms</text>'
        f+=f'<text x="64" text-anchor="end" y="{Y+4}" font-size="14" font-weight="700" class="gn">新请求</text>'
        f+=ln(X(0),Y,X(s),Y,'#147564',2.5)
        f+=f'<circle cx="{X(s)}" cy="{Y}" r="5" fill="#147564"/>'
        for j,pos in enumerate(sorted(set(r.pos)-{127})):
            y=Y+26+18.2*j
            f+=f'<text x="64" text-anchor="end" y="{y+4}" class="dl small">{int(pos)+1}</text>'
            f+=ln(X(-80),y,X(320),y,'#e0e6ea',.7)
            for t in r[r.pos==pos].stamp:
                if -80<=t<=320:f+=ln(X(t),y-5.2,X(t),y+5.2,'#16374b',1.9)
    f+='''<text x="28" y="642" font-size="14" class="dl">浅橙区标出九条流都未收到输出的公共区间。编号按原序列从 1 起，图示各配置第一次有效记录。</text>
    <text x="28" y="670" class="dl" font-size="13">Sunghyun Jun, Chunk First, v1.0, E7 / Azure · CC BY 4.0　｜　重算与绘图，未观测引擎批次或真实路由。</text>
    </svg>'''
    (out/'tcp_raster.svg').write_text(f,encoding='utf-8')
    with sync_playwright() as w:
        b=w.chromium.launch(headless=True)
        p=b.new_page(viewport={'width':980,'height':700},device_scale_factor=1.5)
        p.set_content('<style>html,body{margin:0} svg{display:block}</style>'+f)
        p.evaluate('document.fonts.ready')
        assert p.evaluate('document.documentElement.scrollWidth')==980
        p.screenshot(path=out/'tcp_raster.png')
        b.close()
if __name__=='__main__':
    out=Path(sys.argv[-1])
    if len(sys.argv)>2:sample(Path(sys.argv[1]),out)
    plot(out)