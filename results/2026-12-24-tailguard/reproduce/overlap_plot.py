"""Two views of the same matched observations. Render with Playwright."""
from pathlib import Path
from entry_charts import Chart,ink,green,red,gray,grid,faint
from playwright.sync_api import sync_playwright
import pandas as pd,sys
def main(out,b):
    total=pd.read_csv(out/'overlap_sum.csv').query('series=="pilot" and population=="common"').set_index('arm')
    single=pd.read_csv(out/'overlap_events.csv').query('series=="pilot" and population=="common" and id=="swe-10-30"').set_index('arm')
    w=pd.read_csv(out/'gap_windows.csv').query('series=="pilot" and window=="full"').groupby('arm').sum(numeric_only=True)
    d=Chart(1060,691,'同样 25,289 个输出，低带宽一组多走了 2,361 个生成步')
    t=d.text
    t(24,69,'六卡 1P2D，216 个相同请求。在交接的四个时刻，数同一台 D 先前那批请求还剩多少生成步，最多计本件输出长度。',gray,15)
    t(24,112,'到这个时刻还剩多少次同批生成机会',ink,18,700)
    labels=['两份长度头齐','载荷收齐','两份写完','首次采样']
    fields=['both_header','both_land','ready_ns','first_item_ns']
    X=[76,255,433,596];Y=lambda m:363-(m-3000)*.026
    for k in (4000,6000,8000,10000):
        d.line(70,Y(k),624,Y(k));t(60,Y(k)+4,f'{k//1000}千',gray,13,400,'end')
    for h,lab in zip(X,labels):t(h,387,lab,ink,14,500,'middle')
    for u,col,lab in [('A',green,'5 Gbps'),('B',red,'1 Gbps')]:
        y=[int(total.loc[u,'cover_'+k]) for k in fields]
        d.poly(X,[Y(h) for h in y],col,2.8)
        for i,(h,k) in enumerate(zip(X,y)):
            d.pt(h,Y(k),col,4)
            t((h+34 if u=='A' else h+6) if i==0 else h,Y(k)+(-15 if u=='A' else (42 if i==0 else 23)),f'{k:,}',col,16,700,'middle')
        d.line(387+(0 if u=='A' else 126),106,414+(0 if u=='A' else 126),106,col,3)
        t(422+(0 if u=='A' else 126),111,lab,col,15,600)
    d.line(663,94,663,400)
    t(693,112,'老请求在哪一步全部结束',ink,18,700)
    for i,(col,title) in enumerate([('head_zero','长度头齐时已无'),('lost_on_link','收包期间归零'),('lost_on_write','写入收尾时归零'),('lost_on_wait','等首次采样时归零')]):
        y=192+41*i
        t(693,y,title,ink,15,600 if i==1 else 400)
        for j,(u,color) in enumerate([('A',green),('B',red)]):
            xx=922+j*95
            if not i:t(xx,153,'5 Gbps' if j==0 else '1 Gbps',color,15,600,'end')
            t(xx,y,int(total.loc[u,col]),color,17,700 if i==1 else 400,'end')
    d.line(690,338,1022,338)
    t(693,372,'首次采样仍合批',ink,15,700)
    for j,(u,color) in enumerate([('A',green),('B',red)]):t(922+j*95,372,int(total.loc[u,'n']-total.loc[u,['head_zero','lost_on_link','lost_on_write','lost_on_wait']].sum()),color,17,700,'end')
    d.line(24,413,1033,413)
    t(24,450,'同一对请求的两次相遇',ink,18,700)
    t(247,450,'swe-10-30 加入时，最晚结束的前一批请求都是 swe-15-1。数字是剩余可同批的步数。',gray,15)
    for i,l in enumerate(labels):t(237+218*i,489,l,gray,14,400,'middle')
    for j,(u,color) in enumerate([('A',green),('B',red)]):
        y=531+j*56;t(31,y,'5 Gbps' if j==0 else '1 Gbps',color,16,700)
        for i,h in enumerate(fields):
            x=237+218*i;v=int(single.loc[u,'cover_'+h])
            if i<3:
                d.line(x+34,y-6,x+184,y-6,grid,2)
                d.line(x+177,y-11,x+184,y-6,gray,1.3);d.line(x+177,y-1,x+184,y-6,gray,1.3)
            t(x,y,v,color,21,700,'middle')
    d.line(24,619,1033,619)
    t(24,647,'每台 D 单独计步，同一步有三人就多完成两个输出。只跟踪两边共同完成的请求，保留两臂真实的到达次序与时钟。',gray,14)
    t(24,671,'首次采样列可由实际批次直接重数。前几列使用已知输出长度作事后核查，无法换算成加速比。',gray,14)
    d.finish(b,out,'overlap')
if __name__=='__main__':
    with sync_playwright() as p:
        b=p.chromium.launch(headless=True);main(Path(sys.argv[1]),b);b.close()
