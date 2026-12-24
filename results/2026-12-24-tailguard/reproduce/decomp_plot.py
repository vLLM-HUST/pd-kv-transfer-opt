"""Timelines redrawn from non-text endpoints in DecompBench. See chapter 21."""
from pathlib import Path
import sys
import pandas as pd
from playwright.sync_api import sync_playwright
def chart(out):
    v=pd.read_csv(out/'decomp_progress.csv').query('rps==0.4 and eligible')
    a=pd.read_csv(out/'decomp_32k.csv').query('arch=="A" and rps==0.4 and replicate==1')
    green='#007568';red='#bd4f26';gray='#567080';grid='#dbe6e8';ink='#13344a'
    f=['''<svg xmlns="http://www.w3.org/2000/svg" width="990" height="728" viewBox="0 0 990 728" role="img">
<title>同四张卡上，流水线分离在结束前被最后一条请求反超</title>
<style>text{font-family:Arial,"Microsoft YaHei","Noto Sans SC",sans-serif}path{fill:none;stroke-linejoin:round;stroke-linecap:round}</style><rect width="990" height="728" fill="white"/>''']
    def txt(x,y,value,c=ink,size=15,weight=400,anchor='start'):
        f.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    def line(a,b,u,v,c=grid,w=1,ds='none'):
        f.append(f'<path d="M{a:.2f},{b:.2f} L{u:.2f},{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{ds}"/>')
    def marker(x,y,c,w=3,fill=None):
        f.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{w}" stroke="{c}" stroke-width="1.6" fill="{fill or c}"/>')
    txt(26,36,'每轮先完成 71 条，最后一条让分离丢掉了总吞吐优势',size=23,weight=700)
    txt(26,65,'四张 A100，32K 输入、32 个输出，每 2.5 秒一条。点在零线下表示分离更早完成。',gray,16)
    X=lambda i:97+(i-49)*11.6
    Y=lambda u:226-119*u
    for t in [-.5,0,.5,1]:
        line(X(49),Y(t),X(120),Y(t),gray if t==0 else grid,1.2)
        txt(X(49)-12,Y(t)+5,f'{t:+.1f}' if t else '0',gray,14,400,'end')
    txt(36,95,'差值 / 秒',gray,14)
    for i in [49,60,70,80,90,100,110,120]:
        line(X(i),Y(-.5)+2,X(i),Y(-.5)+6)
        txt(X(i),Y(-.5)+24,str(i),gray,14,400,'middle')
    colors=[green,ink,red]
    for i,color in enumerate(colors,1):
        marker(X(50)+90*(i-1),131,color,3)
        txt(X(50)+90*(i-1)+10,136,f'第 {i} 次',color,14)
        for q in v[v['repeat']==i].itertuples():
            marker(X(q.pos+1),Y(q.finish_delta),color,2.3)
    txt(910,170,'最后一条晚 0.855 至 1.012 秒',red,15,600,'end')
    txt(925,329,'按计划投放顺序编号，前 48 条为预热',gray,13,400,'end')
    txt(26,362,'第一轮最后三条，共用一条时间轴',size=22,weight=700)
    txt(26,390,'细线从计划发出算起。空心点为首个流事件，实心点为收尾。统一流水线直到下一条出现首项才收完前一条。',gray,15)
    X=lambda t:143+(t-292.5)*78.7
    for t in [292.5,295,297.5,300,302.5]:
        line(X(t),407,X(t),641,grid,1.2,'5 4')
        txt(X(t),663,f'{t:g}',gray,14,400,'middle')
    txt(964,663,'秒',gray,14)
    for h,row in enumerate(v[(v['repeat']==1)&(v.pos>=117)].itertuples()):
        i=row.pos+1; m=a[a.pos==row.pos].iloc[0]
        y=425+81*h
        txt(17,y+24,f'{i}',ink,15,700)
        for j,(name,col,start,stop) in enumerate([('统一 PP4',green,row.a_first_hi,row.a_finish),
                    ('分离 2+2',red,row.b_first_hi,row.b_finish),('四副本',gray,m.first_hi,m.finish)]):
            b=y+20*j
            txt(131,b+4,name,col,13,600,'end')
            line(X(row.scheduled),b,X(start),b,col,1.3)
            line(X(start),b,X(stop),b,col,5)
            marker(X(start),b,col,4.3,'white')
            marker(X(stop),b,col,4.3)
            if j<2:txt(X(stop)+10,b+4,f'{stop:.3f}',col,13)
        if h==2:continue
        cross=v.query('repeat==1 and pos==@i').iloc[0].a_first_hi
        line(X(cross),y+5,X(cross),y+74,green,1.2,'3 3')
    txt(26,700,'据 J. Yang 等 DecompBench 公开计时重算，首个流事件用时间上界标记。这里没有 GPU 内核的执行时刻。',gray,14)
    f.append('</svg>')
    svg=''.join(f);(out/'decomp_end.svg').write_text(svg,encoding='utf-8')
    with sync_playwright() as w:
        b=w.chromium.launch(headless=True);p=b.new_page(viewport={'width':990,'height':728},device_scale_factor=1.5)
        p.set_content('<style>html,body{margin:0}svg{display:block}</style>'+svg)
        p.evaluate('document.fonts.ready')
        assert p.evaluate('document.documentElement.scrollWidth')==990
        p.screenshot(path=out/'decomp_end.png');b.close()
if __name__=='__main__':chart(Path(sys.argv[1]))
