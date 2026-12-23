"""Classify the full payload of each successful request. No comparison of absolute rates across platforms."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from entry_charts import Chart,ink,green,red,gray,grid,gold,faint
from r43_reuse import PER_PAGE,TAIL

def rows(folder):
 d=pd.read_csv(folder/'joined.csv')
 p=pd.read_csv(folder/'plan.csv')
 ck=pd.read_csv(folder/'cross_first.csv')
 owners=ck[ck.page_class>0].groupby('page_class').session.nunique()
 assert len(owners)==44 and owners.eq(1).all() and len(ck)==3243
 x=d[d.end_s.notna()&d.output.gt(0)].merge(p[['id','session','turn','first','decode','W','best','base']],on=['id','session','decode'],validate='m:1')
 assert len(x)==816 and (x.W==x.prompt-1).all()
 assert x.groupby(['series','arm','session']).decode.nunique().eq(1).all()
 # warmup + every earlier completed job, no implicit use of future/siblings
 for _,z in x.groupby(['series','arm','session']):
  assert sorted(z.turn)==list(range(int(z['first'].iloc[0]),int(z.turn.max())+1))
 assert (x.W%2048>0).all()
 x['seen']=x.best//2048
 x['new']=x.W//2048-x.seen
 x['late']=x.seen-x.d_hits_r0
 x['p_late']=x.seen-x.p_hit//2048
 assert (x.d_hits_r0==x.d_hits_r1).all() and (x.late==0).all()
 assert (x.p_late>=0).all() and (x.p_late.sum()==5)
 assert (x.wire_B==TAIL+(x.new+x.late+1)*PER_PAGE).all()
 u=pd.read_csv(folder/'r43_pages.csv')
 r=pd.read_csv(folder/'r43_paths.csv')
 y=u[(u.side=='D')&(u.lane=='traced')&(u.t>0)].merge(r[['case','lane','s','t','wire']],on=['case','lane','s','t'],validate='1:1')
 assert len(y)==412
 records=[]
 def record(source,arm,scope,n,novel,second,late,actual,P_miss=None):
  a=dict(source=source,arm=arm,scope=scope,n=n,first_B=novel*PER_PAGE,other_B=second*PER_PAGE,return_B=late*PER_PAGE,
         tail_page_B=PER_PAGE*n,terminal_B=TAIL*n)
  assert sum(v for k,v in a.items() if k.endswith('_B'))==actual
  a.update(wire_B=actual,P_seen_without_initial_hit=P_miss)
  records.append(a)
 for case,z in y.groupby('case'):
  record('r43',case,'successors',len(z),z.novel.sum(),z.second.sum(),z.unrecovered.sum(),z.wire.sum())
 for (series,arm),g in x.groupby(['series','arm']):
  for name,z in [('all',g),('after_first',g[g.turn>g['first']]),('first_after_warmup',g[g.turn==g['first']])]:
   record(series,arm,name,len(z),z.new.sum(),0,z.late.sum(),z.wire_B.sum(),z.p_late.sum())
 v=pd.DataFrame(records)
 v.to_csv(folder/'page_contrast.csv',index=False)
 print(v[v.scope.isin(['all','successors'])].to_string(index=False))
 return v

def draw(folder,b,y):
 q=pd.read_csv(folder/'r43_pairs.csv').query('side=="D" and pair=="new_seen" and subset=="all"').set_index('field')
 f=Chart(1080,655,'跨站传的是什么，取决于历史留在了哪里')
 t=f.text
 t(24,68,'只看前向状态载荷。两项实验各自按 100% 展开，带宽、部署、模型切分和输入都不同。',gray,16)
 data=[('历史两轮',y[y.source=='r43']),('本周 5 Gbps',y[(y.source=='pilot')&(y.arm=='A')&(y.scope=='all')]),('本周 1 Gbps',y[(y.source=='pilot')&(y.arm=='B')&(y.scope=='all')])]
 cs=[('other_B',red,'另一 D 见过的整页'),('return_B',gold,'本 D 见过却要再取'),('first_B','#518499','首次出现的整页'),('tail_page_B','#97bdba','未填满的一页'),('terminal_B',green,'递归和卷积状态')]
 for i,(_,c,lab) in enumerate(cs):
  x=[24,248,488,697,875][i]
  f.box(x,103,20,13,c);t(x+28,116,lab,ink,15,500)
 for i,(name,d) in enumerate(data):
  h=147+i*56
  t(24,h+21,name,ink,16,600)
  s=d.sum(numeric_only=True);total=s.wire_B
  x=162
  for key,c,lab in cs:
   z=s[key]/total;w=z*740
   if w:
    f.box(x,h,w,32,c)
    if w>56:t(x+w/2,h+22,f'{z:.1%}','white' if c not in [gold,'#97bdba'] else ink,15,700,'middle')
    x+=w
  t(1050,h+22,f'{total/1e9:.2f} GB',ink,16,600,'end')
 t(24,328,'历史 412 次续轮的金色段占 3.0%。本周 245 和 219 次均已单轮预热，历史整页全部在本站找回。',gray,15)
 f.line(24,353,1050,353)
 t(24,395,'在历史两轮中，同一输入交给见过它的 D，究竟赢了几对？',ink,20,700)
 t(24,426,'60 对里一边首次访问另一 D，另一边去曾经使用的 D。每行各自计数，带宽和排队也在变。',gray,15)
 for i,(label,k) in enumerate([('前向载荷更小','wire'),('分配至就绪更短','Drestore'),('交给 D 至首块更短','Dfirst'),('客户端首项更早','TTFT')]):
  x=25+i*262;u=q.loc[k]
  t(x,469,label,ink,16,600)
  t(x,514,f'{int(u.smaller_b)} / {int(u.n)}',green,28,700)
  f.box(x,531,220,11,grid);f.box(x,531,220*u.smaller_b/u.n,11,green)
 t(24,591,'60 对里前向载荷合计 164.46 → 14.18 GB。四项同时改善的只有 9 对。',ink,17,600)
 t(24,626,'历史为 r43 独立采样，D0 与 D1 在同一主机。本周为六卡首次回放。不同路径配对只定位差异，不能据此推断绑定收益。',gray,15)
 f.finish(b,folder,'page_contrast')

if __name__=='__main__':
 folder=Path(sys.argv[1]);y=rows(folder)
 with sync_playwright() as g:
  b=g.chromium.launch(headless=True);draw(folder,b,y);b.close()