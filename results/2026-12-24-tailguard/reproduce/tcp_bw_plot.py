"""Build from saved tables only. Source timings: Sunghyun Jun, Chunk First. CC BY 4.0."""
from pathlib import Path
import sys
import pandas as pd
from playwright.sync_api import sync_playwright

def plot(out):
    v=pd.read_csv(out/'tcp_bw_pairs.csv')
    q=pd.read_csv(out/'tcp_relay_k.csv')
    green='#007568';red='#bd4f26';gray='#607687';grid='#dde6e7';ink='#13344a'
    f=['''<svg xmlns="http://www.w3.org/2000/svg" width="960" height="674" viewBox="0 0 960 674" role="img">
<title>同一批请求下的首字实测与接力端所需工作量</title>
<style>text{font-family:Arial,"Microsoft YaHei","Noto Sans SC",sans-serif}path{fill:none;stroke-linejoin:round;stroke-linecap:round}</style><rect width="960" height="674" fill="white"/>''']
    def txt(x,y,value,c=ink,size=15,weight=400,anchor='start'):
        f.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    def line(a,b,u,v,c=grid,w=1,ds='none'):
        f.append(f'<path d="M{a:.2f},{b:.2f} L{u:.2f},{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{ds}"/>')
    def marker(x,y,c,w=3):
        f.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{w}" fill="{c}"/>')
    txt(26,34,'同一批 100 条请求，低带宽让每条都更慢',size=23,weight=700)
    txt(26,62,'外部实测　每个点是一条请求，横轴按提交时刻排列。首字 P99 从 0.86 秒升到 8.18 秒。',gray,15)
    X=lambda a:70+4.2*a
    Y=lambda b:273-b*20.6
    for h in range(0,9,2):
        line(70,Y(h),910,Y(h));txt(55,Y(h)+5,str(h),gray,14,anchor='end')
    for a in range(0,201,20):
        line(X(a),Y(0),X(a),Y(0)+5);txt(X(a),Y(0)+21,str(a),gray,13,anchor='middle')
    txt(33,91,'秒',gray,13)
    txt(933,294,'秒',gray,13)
    for h,color in [('1',red),('5',green)]:
        e=v[v.config==h]
        for x,y in zip(e.arrival_s,e.ttft_s):
            marker(X(x),Y(y),color)
    for j,(h,color) in enumerate([('1',red),('5',green)]):
        marker(98,115+24*j,color,4)
        txt(112,120+24*j,h+' Gbps',color,15,600)
    txt(26,335,'只改变要保住的交付进度，接力需求就会变化',size=22,weight=700)
    txt(26,359,'条件计算　给足重排与抢占，首项免费。纵轴是接力端至少承担的输出数占全部 51,200 项的比例。',gray,15)
    X=lambda a:70+28*(a-70)
    Y=lambda b:579-b*8.3
    for h in [0,5,10,15,20]:
        line(X(70),Y(h),X(100),Y(h))
        txt(56,Y(h)+5,str(h)+'%',gray,14,anchor='end')
    for a in range(70,101,5):
        line(X(a),Y(0),X(a),Y(0)+5)
        txt(X(a),Y(0)+21,str(a),gray,13,anchor='middle')
    txt(936,600,'条',gray,13)
    line(70,Y(6.2),910,Y(6.2),gray,1.4,'5 5')
    txt(292,Y(6.2)+18,'PDD 论文中的 6.2% 仅作参照',gray,13,500,'end')
    for name,col,s,fx,fy in [('every',red,'逐项不晚于 5 Gbps',94,16.9),('slack500',green,'每项多给 0.5 秒',97,10.4),('gap50',ink,'原首字时限，随后每步 50 ms',95,2.4)]:
        e=q[(q.bytes_assumed==146800640)&(q.gbps==1)&(q.goal==name)&(q.k>=70)]
        assert len(e)==31
        val=e.lower/512
        pts=' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in zip(e.k,val))
        f.append(f'<polyline points="{pts}" fill="none" stroke-width="2.7" stroke="{col}"/>')
        marker(X(100),Y(val.iloc[-1]),col,4)
        at={'every':30,'slack500':340,'gap50':630}[name]
        line(at,387,at+17,387,col,3)
        txt(at+25,392,s+'　'+f'{val.iloc[-1]:.2f}%',col,14,600)
    txt(26,631,'横轴为要保护的请求数，可任选最省的那些。假设每次主端接手至少需 140 MiB，1 Gbps，突发额度 10 ms。',gray,14)
    txt(26,654,'Sunghyun Jun, Chunk First, v1.0, D2-2 · CC BY 4.0　｜　上图为测量重绘，下图为独立下界，未实测接力。',gray,13)
    f.append('</svg>')
    s=''.join(f)
    (out/'tcp_bw_plot.svg').write_text(s,encoding='utf-8')
    with sync_playwright() as w:
        b=w.chromium.launch(headless=True)
        p=b.new_page(viewport={'width':960,'height':674},device_scale_factor=1.5)
        p.set_content('<style>html,body{margin:0}svg{display:block}</style>'+s)
        p.evaluate('document.fonts.ready')
        assert p.evaluate('document.documentElement.scrollWidth')==960
        p.screenshot(path=out/'tcp_bw_plot.png')
        b.close()
if __name__=='__main__':plot(Path(sys.argv[1]))
