"""Arrival-to-use brackets and retention under an unmodified timeline."""
from pathlib import Path
import pandas as pd,numpy as np,sys
from playwright.sync_api import sync_playwright
from entry_charts import Chart,ink,red,green,gray,grid,gold,faint
def draw(out,b):
    p=pd.read_csv(out/'warm_bracket.csv')
    x=p.query('series=="pilot" & arm=="B" & id=="swe-27-107"').iloc[0]
    w=pd.read_csv(out/'warm_path.csv').query('series=="pilot" & arm=="B" & id=="swe-27-107"').iloc[0]
    q=pd.read_csv(out/'warm_limits_total.csv').query('series=="pilot" & arm=="B" & mode=="recorded"').set_index('delay')
    v=pd.read_csv(out/'warm_shadow_total.csv').query('series=="pilot" & arm=="B" & mode=="page" & cap==172 & pad==0').set_index('delay')
    holds=pd.read_csv(out/'warm_bracket_limits.csv').query('series=="pilot" & arm=="B" & mode=="recorded"').sum(numeric_only=True)
    a=pd.read_csv(out/'warm_bracket_total.csv').query('test=="certain"')
    assert a.met.sum()==672 and a.n.sum()==677 and x.certain_demand==356
    r=pd.read_csv(out/'warm_cases.csv').query('series=="pilot" & arm=="B"')
    hot=r[r.enough & (r.new_input<=512)]
    f=Chart(1080,703,'工具很快返回，D 真正要用历史时已过去半分钟')
    t=f.text
    t(24,68,'本周六卡　1 Gbps　｜　以 swe-27-107 为例。上半图用实测时序限定调度范围，下半图用相同顺序检查容量。',gray,16)
    t(24,112,'客户端和 D0 共用的时钟',ink,18,700)
    t(1050,112,'浅绿为确定排队的区间，金色为首次调度的可能区间　｜　秒',gray,14,400,'end')
    X=lambda u:52+(u-102)*24.3
    Y=206
    s=x.start/1e9;end=x.post/1e9
    early=x.earliest/1e9;hi=x.latest/1e9
    f.box(X(s+x.slack_s),188,X(early)-X(s+x.slack_s),36,faint)
    f.line(X(102),Y,X(142),Y,gray,1.6)
    f.box(X(early),Y-7,X(hi)-X(early),14,gold)
    for i,(stamp,txt,c,h,y,anc) in enumerate([
         (w.prev_finish/1e9,'上轮结束',ink,28,169,'start'),
         (s,'本轮提交',green,61,254,'start'),
         (w.cross_at/1e9,'D0 其余请求的新增需求累计到 172 块',red,432,169,'middle'),
         (early,'P 最早可能选中本轮',ink,880,169,'middle'),
         (end,'P 返回后才交给 D0',ink,1051,254,'end')]):
        xx=X(stamp)
        f.line(xx,Y,xx,181 if y<200 else 232,c,1.5)
        f.pt(xx,Y,c,4)
        t(h,y,(f'{stamp:.3f}　'+txt),c,15,600,anc)
    t(467,254,'同一台 D，12 件新请求累计需 356 块',red,15,600,'middle')
    t(24,298,'P 的本机排队记录跨了 35.256 秒。即使把开头放在客户端提交时，首次调度也不早于 138.220 秒。',gray,15)
    f.line(24,320,1052,320)
    t(24,358,'要一直把上轮可用整页留在 D，最多能保住几成？',ink,18,700)
    t(1048,358,'184 次续轮，4,363 个可复用整页',gray,15,400,'end')
    t(24,388,'保留到指定时刻，比较知道全部后继的最优选择和只保留最近完成历史的简单策略。',gray,15)
    for i,d in enumerate(['0','4','8','16','early','post']):
        if d=='early':
            best=holds.upper/holds.pages;act=holds.online/holds.pages
        else:
            best=q.loc[d,'max_pct']/100;act=v.loc[d,'fraction']
        x0=88+i*165;y=565
        f.line(x0-54,y,x0+66,y,gray)
        for k,(z,c) in enumerate([(best,green),(act,red)]):
            mid=x0-23+56*k
            f.box(mid-20,y-132*z,40,132*z,c)
            t(mid,y-132*z-7,f'{z:.1%}' if z else '0',c,14,600,'middle')
        name=['客户端提交','再等 4 秒','再等 8 秒','再等 16 秒','P 最早调度','交给 D'][i]
        t(x0+4,y+26,name,ink,15,600,'middle')
    for i,(c,name) in enumerate([(green,'知道未来的容量上限'),(red,'保留近期完成的整页')]):
        xc=282+252*i
        f.box(xc,618,21,11,c);t(xc+32,629,name,c,15,600)
    t(24,666,'每卡 172 块。固定D 的原驻留区间代理，只留 Attention，不改到达、执行和回收。柱子不表示实测命中率。',gray,15)
    t(24,689,'前四组从客户端提交算起。最后两组使用各请求自己的时刻。要在 D 真正接续，还需要合法的递归与卷积状态。',gray,15)
    f.finish(b,out,'warm')
if __name__=='__main__':
    with sync_playwright() as g:
        b=g.chromium.launch(headless=True);draw(Path(sys.argv[1]),b);b.close()