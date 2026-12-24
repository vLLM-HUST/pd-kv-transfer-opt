"""Plot the workload diagnostic from exported tables, no timing model."""
from entry_charts import Chart,green,red,gray,ink,grid,faint
from playwright.sync_api import sync_playwright
import sys,pandas as pd,numpy as np
from pathlib import Path
def draw(out,b):
    w=pd.read_csv(out/'cut_view.csv')
    t=w[(w.tag=='trim')&(w.group=='all')&(w.q<=.5)]
    c=Chart(1040,640,'远端能做多少输出，决定整单派走多少输入')
    txt=c.text
    txt(24,69,'本周 32 条会话的 1,647 个续轮，去除特殊末轮。给路由器完整未来和无限历史。点为放宽上界，线连接各档。',gray,16)
    X=lambda h:74+h*1170
    Y=lambda z:538-z*399
    for v in [0,.2,.4,.6,.8,1]:
        c.line(74,Y(v),659,Y(v))
        txt(57,Y(v)+5,f'{v:.0%}',gray,14,400,'end')
    txt(25,109,'近端能免算的新增输入位置占比',ink,16,600)
    for v in np.arange(0,0.51,.1):txt(X(v),563,f'{v:.0%}',gray,14,400,'middle')
    txt(372,595,'远端最多承担的输出 token 占比',ink,16,600,'middle')
    c.line(X(.10),133,X(.10),538,gray,1.3,'4,5')
    for name,clr,label in [('per_turn',red,'只看首次出现'),('tree',green,'追到所有后继'),('segment',gray,'整段同一站')]:
        h=t[t.q==.1][name].iat[0]
        c.poly(X(t.q),Y(t[name]),clr,3)
        c.pt(X(.10),Y(h),clr,4)
        xx=X(.10)+22 if name!='tree' else X(.10)-26
        yy=Y(h)+30 if name=='per_turn' else Y(h)-47 if name=='tree' else Y(h)+39
        if name=='tree':xx-=35
        txt(xx,yy,label+'  '+f'{h:.2%}',clr,15,700)
    c.line(691,111,691,545,grid)
    txt(716,121,'同为远端至多 10% 的输出',ink,18,700)
    txt(716,148,'各自的最优上界',gray,15)
    for i,(tag,group,label) in enumerate([
        ('pilotA','all','5 Gbps 首轮成功清单'),('plan','all','保留 14 个特殊末轮'),
        ('trim','all','去除特殊末轮'),('validTrim','all','同源较长片段'),
        ('free','all','FreeInference 全部'),('free','extension','其中仅追加的片段'),
        ('wekamain','all','AgentX 主会话')]):
        y=182+i*53
        a=w[(w.tag==tag)&(w.group==group)&(w.q==.1)].tree.iat[0]
        txt(716,y,label,ink,15,400)
        txt(1005,y,f'{a:.2%}',ink,16,700,'end')
        c.box(716,y+10,284,8,'#ecf2f3',3)
        c.box(716,y+10,a*284,8,green if i not in (0,1) else '#8da6b6',3)
    c.line(23,607,1015,607)
    txt(24,630,'只看首次出现会漏掉必须在近端重算的历史。不同负载的输入和输出口径见正文。10% 为假设，未测到该设备上限。',gray,14)
    c.finish(b,out,'cut_curve')
if __name__=='__main__':
    with sync_playwright() as p:
        b=p.chromium.launch(headless=True);draw(Path(sys.argv[1]),b);b.close()