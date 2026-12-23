"""Conditional comparisons on the same 216 requests and exact timestamps."""
import sys
from pathlib import Path
import pandas as pd
from playwright.sync_api import sync_playwright
from entry_charts import Chart,red,green,ink,gray,gold,faint,grid
def draw(folder,b):
    def read(kind):
        z=pd.read_csv(folder/kind)
        return z[(z.series=='pilot')&(z.arm=='B')]
    f=read('front_summary.csv').set_index('policy')
    g=read('guarded_summary.csv').query('case==0 and depth<=1').set_index('policy')
    s=read('prior_summary.csv').query("busy=='pull' and prep==0 and mode=='head'").iloc[0]
    rows=[('原拉取时刻才可发','pull'),('提前发递归与卷积状态','state'),
          ('再加未满的最后一页','tail'),('入队便知道全部缺页','all')]
    end=int(f.loc['pull','lost'])
    chart=Chart(1080,693,'谁能赶上收包期间走掉的 4,886 次合批机会？')
    t=chart.text
    t(24,69,'首轮 1 Gbps，固定两台 D 的原采样时刻。219 件都传完，216 件共同请求计分。只考查收齐载荷。',gray,16)
    chart.box(24,98,21,13,green);t(54,111,'简单规则，正常拉取优先',ink,16,500)
    chart.box(313,98,21,13,'#b8d7d3');t(343,111,'知道未来的最优时间表，要求每件都不晚于原实测',ink,16,500)
    t(1047,111,'单位为次',gray,15,400,'end')
    x=253;W=746;X=lambda n:x+n*W/end
    for i in [0,1000,2000,3000,4000,end]:
        t(X(i),147,f'{i:,}',gray,14,400,'middle')
        chart.line(X(i),158,X(i),405,grid,1)
    for j,(name,k) in enumerate(rows):
        y=164+62*j
        val=int(g.loc[k,'credit']);opt=int(f.loc[k,'hold'])
        t(24,y+23,name,ink,17,700 if k=='tail' else 500)
        chart.box(x,y,X(opt)-x,32,'#b8d7d3',1)
        chart.box(x,y,X(val)-x,32,green,1)
        t(X(val)-10,y+22,f'{val:,}','white',17,600,'end')
        t(X(opt)+10,y+22,f'{opt:,}',ink,17,600)
    t(25,426,'第一行简单规则有 4 件晚于原实测，后三行均为 0。第三行只用入队时能确定必传的 106.33 MB。',gray,15)
    chart.line(24,452,1054,452)
    t(24,488,'拿掉“提前发完，后面还能继续腾出时间”的假设',ink,20,700)
    t(24,519,'原来有任一拉取尚未收齐时均不预发。只有队首已进入、还没轮到拉取时可以使用剩余时间。',gray,15)
    for n,(k,v) in enumerate([('任何拉取都不在途',f'{s.available_s:.2f} 秒'),('其中有排队需求',f'{s.queued_s:.2f} 秒'),('规则实际预发',f'{s.early_GB:.2f} GB'),('完整预发两份必传部分',f'{int(s.sent)} / {int(g.loc["tail","n"])} 件')]):
        x0=25+260*n;t(x0,560,k,ink,16,500);t(x0,603,v,red if n==3 else ink,29,700)
    t(24,644,'若还要避开 D 本地恢复与写入，余下能用的时间只有 32 毫秒。提前传要能和端点工作并行。',ink,16,500)
    t(24,672,'条件上限及构造都未重跑排队、写设备、生成与工具请求。合批机会不能换算成节省的时间或吞吐。',gray,15)
    chart.finish(b,folder,'early')
if __name__=='__main__':
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True);draw(Path(sys.argv[1]),browser);browser.close()
