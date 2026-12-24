"""Draw measured series from the local aggregate tables and Jun E5 (attribution below)."""
from pathlib import Path
import sys,html
import pandas as pd,numpy as np
from playwright.sync_api import sync_playwright
green='#007568';red='#b44321';gray='#566d7e';grid='#dbe4e8';ink='#14344a';gold='#d19b49';faint='#eaf4f3'
class Chart:
    def __init__(self,w,h,title):
        self.w=w;self.h=h
        self.data=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">
<title>{html.escape(title)}</title>
<style>text{{font-family:Arial,"Microsoft YaHei","Noto Sans SC",sans-serif}}path{{fill:none;stroke-linejoin:round;stroke-linecap:round}}</style>
<rect width="{w}" height="{h}" fill="white"/>''']
        self.text(24,37,title,size=24,weight=700)
    def text(self,x,y,value,c=ink,size=15,weight=400,anchor='start'):
        self.data.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>')
    def box(self,x,y,w,h,c,rx=0):
        self.data.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{c}" rx="{rx}"/>')
    def line(self,a,b,u,v,c=grid,w=1,ds='none'):
        self.data.append(f'<path d="M{a:.2f},{b:.2f} L{u:.2f},{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{ds}"/>')
    def pt(self,x,y,c,w=3,fill=None):
        self.data.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{w}" stroke="{c}" stroke-width="1.2" fill="{fill or c}"/>')
    def poly(self,x,y,c,w=2):
        coords=' '.join(f'{u:.2f},{v:.2f}' for u,v in zip(x,y))
        self.data.append(f'<polyline points="{coords}" fill="none" stroke-width="{w}" stroke="{c}"/>')
    def finish(self,b,out,name):
        s=''.join(self.data)+'</svg>'
        (out/(name+'.svg')).write_text(s,encoding='utf8')
        p=b.new_page(viewport={'width':self.w,'height':self.h},device_scale_factor=1.5)
        p.set_content('<style>html,body{margin:0}svg{display:block}</style>'+s)
        p.evaluate('document.fonts.ready')
        bb=p.locator('svg text').evaluate_all('els => els.map(e=> {let q=e.getBBox();return [e.innerHTML,q.x,q.y,q.x+q.width,q.y+q.height]})')
        for v,x,y,w,h in bb:assert min(x,y)>0 and w<self.w and h<self.h,(v,x,y,w,h)
        p.screenshot(path=out/(name+'.png'));p.close()
def inflight(out,b):
    r=pd.read_csv(out/'inflight_aligned.csv').query('subset=="all" and offset>=-5 and offset<=8')
    x=pd.read_csv(out/'inflight_pairs.csv')
    u=pd.read_csv(out/'inflight_threshold.csv').groupby('threshold').sum(numeric_only=True)
    c=Chart(990,730,'新请求第一次出字时，老请求的客户端间隔突然拉长')
    txt=c.text
    txt(24,66,'本周四轮实测　相同带宽、同一请求的同一输出位置，在两次运行中分别碰上和没碰上新请求加入。',gray,15)
    X=lambda i:95+(i+5)*63
    Y=lambda n:310-n*2.25
    c.box(X(0)-23,83,46,228,faint)
    for h in [0,20,40,60,80,100]:
        c.line(78,Y(h),940,Y(h));txt(60,Y(h)+5,h,gray,14,400,'end')
    txt(14,90,'ms',gray,13)
    for i in r.offset:txt(X(i),332,str(i) if i<=0 else '+'+str(i),red if i==0 else gray,14,600 if i==0 else 400,'middle')
    for j,(field,color,title) in enumerate([('client',red,'当步有新请求加入'),('client_ctl',green,'同一位置没有加入')]):
        c.poly(X(r.offset),Y(r[field]),color,2.6)
        for pos,n in zip(r.offset,r[field]):c.pt(X(pos),Y(n),color,3.2)
        c.line(665,103+26*j,699,103+26*j,color,3)
        txt(710,108+26*j,title,color,15,600)
        d=r.query('offset==0')[field].iat[0]
        txt(X(0)+17,Y(d)-1-(15 if j else 0),f'{d:.2f} ms',color,16,700)
    txt(26,360,'0 为加入的那一步。横轴单位为相邻输出间隔，纵轴是客户端平均值。第 0 项 290 对，第 5 项 282 对。',gray,14)
    txt(26,410,'老请求下一个输出晚了多少，看到第六个间隔又差多少',size=21,weight=700)
    y=x.dropna(subset=['span','span_control'])
    c.line(225,440,225,597,gray,1.3)
    X=lambda n:225+8.0*n
    for j,(label,a,d) in enumerate([('单个间隔',y.diff_sample.mean(),y.diff_delta.mean()),('加上随后五个间隔',y.diff_work6.mean(),y.diff_tail6.mean())]):
        top=456+j*76
        txt(202,top+22,label,ink,15,600,'end')
        c.box(X(0),top,a*8,32,green,2)
        txt(X(a/2),top+22,f'采样间隔 +{a:.2f}','white',15,600,'middle')
        if d>0:
            c.box(X(a),top,d*8,32,red,2);txt(X(a+d/2),top+22,f'采样后滞后变化 +{d:.2f}','white',15,600,'middle')
        else:
            c.box(X(a+d),top,abs(d)*8,32,'#d0dee6')
            c.line(X(a+d),top-2,X(a+d),top+34,ink,1.2)
            c.line(X(a),top+16,X(a+d),top+16,ink,1.8)
            for sgn in [-1,1]:c.line(X(a+d)+5,top+16+sgn*5,X(a+d),top+16,ink,1.8)
            txt(X(a)+16,top+22,f'采样后滞后变化 {d:.2f}',gray,15,600)
        txt(max(792,X(a+d)+24),top+22,f'合计 +{a+d:.2f} ms',ink,16,700)
    txt(25,608,'两行固定为同一批有足够后续输出的 282 对。采样时钟来自 D 的 rank 0 主机。',gray,14)
    txt(25,637,'延长观察后，首轮碰上加入的一组差 −0.73 毫秒，诊断轮碰上的一组差 +46.07 毫秒。',gray,14)
    c.line(25,657,956,657)
    txt(25,688,'全部 93,480 个间隔中，仅 333 个正逢加入。其中有 130 个超过 100 毫秒，占所有这类停顿的 82.3%。',ink,15,600)
    txt(25,712,'来源为 1P2D 首轮和诊断轮。诊断改变了观测方式与一张卡，不可将匹配差视为单独改动准入的收益。',gray,13)
    c.finish(b,out,'inflight_gap')
def jun(out,b):
    c=Chart(990,754,'新输入到来时，14 条老请求同时出现两段长停顿')
    txt=c.text
    txt(24,66,'两台各一张 RTX PRO 6000，31B 模型，一台一个完整副本。横线从某次输出连到下一次，点是客户端到达。',gray,15)
    e=pd.read_csv(out/'busy_events.csv').query('config=="31_B2" and rate==1 and nearest==76').sort_values('victim')
    assert len(e)==14
    k=e.new_first.iat[0]
    X=lambda v:124+(v-74270)*1.22
    c.box(X(k)-2,100,4,231,faint)
    for t in [74300,74400,74500,74600,74700,74800,74900]:
        c.line(X(t),102,X(t),314);txt(X(t),342,f'{t/1e3:.1f}',gray,13,400,'middle')
    txt(943,342,'秒',gray,14)
    for j,r in enumerate(e.itertuples()):
        y=111+j*14
        txt(102,y+4,'第 '+str(r.victim+1)+' 条',gray,11,400,'end')
        c.line(X(r.start),y,X(r.middle),y,red,1.6);c.line(X(r.middle),y,X(r.stop),y,green,1.6)
        for time,col in [(r.start,red),(r.middle,red),(r.stop,green)]:c.pt(X(time),y,col,2.1)
    c.line(X(e.new_start.iat[0]),92,X(e.new_start.iat[0]),305,ink,1.1,'3 4')
    txt(X(e.new_start.iat[0]),88,'第 77 条提交',ink,14,600,'middle')
    txt(X(k),88,'第 77 条出首项',ink,14,600,'middle')
    c.line(X(k),94,X(k),304,ink,1.0,'2 3')
    txt(391,88,'约 239 毫秒',red,15,600,'middle')
    txt(654,88,'约 191 毫秒',green,15,600,'middle')
    txt(24,381,'分离的首项都晚了，平均从第 182 项起赶上',size=21,weight=700)
    txt(24,408,'180 对同序请求，按各自提交起算。纵轴为分离减双副本，小于零表示分离已经更早交出该项。',gray,15)
    p=pd.read_csv(out/'busy_progress.csv').query('rate==1 and ref=="31_B2"')
    X=lambda v:80+(v-1)*1.65
    Y=lambda n:519-n*.075
    for n in [-1500,-1000,-500,0,500,1000]:
        c.line(80,Y(n),930,Y(n),grid if n else gray)
        txt(66,Y(n)+4,str(n),gray,13,400,'end')
    for i in [1,64,128,182,256,320,384,448,512]:
        txt(X(i),677,str(i),red if i==182 else gray,14,600 if i==182 else 400,'middle')
    txt(951,677,'项',gray,13)
    for j,(field,color,label) in enumerate([('avg_diff',green,'均值'),('p90_diff',red,'配对差的 P90')]):
        c.poly(X(p['item']),Y(p[field]),color,2.4)
        u=p[field].iat[-1]
        c.pt(X(512),Y(u),color,3.5)
        yy=Y(u)-(42 if j else 41)
        c.line(X(512)+1,Y(u)-5,X(512)+1,yy-4,color,1.2)
        txt(X(512)-8,yy,label+' '+f'{u:+.0f} ms',color,15,600,'end')
    c.line(X(182),Y(0),X(182),655,gray,1.0,'4 4')
    txt(24,723,'Sunghyun Jun, Chunk First v1.0, E5 · CC BY 4.0　｜　原始流事件独立配对和重绘。没有设备内核时钟。',gray,14)
    c.finish(b,out,'busy_double')
def main(out):
    with sync_playwright() as w:
        b=w.chromium.launch(headless=True)
        inflight(out,b);jun(out,b)
        b.close()
if __name__=='__main__':main(Path(sys.argv[1]))
