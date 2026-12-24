"""Bandwidth accounting for the same work at the same completion horizon as Dec. 2."""
from pathlib import Path
import sys,math
import pandas as pd
from playwright.sync_api import sync_playwright
from entry_charts import Chart,ink,green,red,gray,grid,gold,faint
from r43_reuse import PER_PAGE as PAGE,TAIL

def run(folder,b):
 x=pd.read_csv(folder/'eight_floor.csv').query('sites==2').set_index('measure')
 d=x.loc['D_in'];p=x.loc['P_compute']
 base=pd.read_csv(folder/'eight_archive.csv').iloc[0]
 pack=pd.read_csv(folder/'eight_network.csv')
 minimal=d.distinct*PAGE+d.partial_pages*PAGE+d.n*TAIL
 r=d.repeated_at_least*PAGE
 h=d.most_additional_first_uses*PAGE
 assert base.payload==minimal+r+h
 assert p.missing*2048+p.residue_positions==base.p_work
 data=[]
 for v in [1.,1.5,2.,2.5,3.,5.]:
  u=base.span_s*v/8*1e9
  data.append(dict(Gbps=v,budget_B=u,remain_floor_if_other_free_B=r,
    same_destination_cut_despite_free_others_B=max(0,r-u),
    compulsory_shortfall_even_all_prior_reused_B=max(0,minimal-u),
    required_cut_B=max(0,base.payload-u),extra_first_ceiling_B=h,
    required_if_no_extra_first_use_B=max(0,base.payload-u-h)))
 pd.DataFrame(data).to_csv(folder/'eight_budgets.csv',index=False)
 f=Chart(1080,640,'没有逐件路由，也能给重复工作量一个下界')
 t=f.text
 t(24,70,'12 月 2 日八卡　｜　32 个完整 SWE 会话，3,243 轮，513,993 个输出，3,092.961 秒，166.18 token/s。',gray,16)
 t(24,116,'每一页最多要在两台 D 上各初次处理一次',ink,19,700)
 for i,(a1,a2,c) in enumerate([('2,868','种完整前缀页',ink),('667','种只出现一次',gray),('2,201','种可能首次到另一 D',green),('5,069','次初次处理的上限',ink)]):
  xx=27+i*261
  t(xx,165,a1,c,28,700);t(xx,191,a2,gray,15)
 f.line(24,213,1052,213)
 t(24,255,'前向实测 1,181.85 GB，分给重复历史最少的一种记账方式',ink,19,700)
 X=lambda v:32+v/base.payload*1000
 a=0
 for y,c,key in [(r,red,'本 D 处理过的整页至少'),(h,gold,'其他'),(minimal,'#528597','不同整页、尾页与混合状态')]:
  f.box(X(a),286,X(y)-32,45,c)
  t((X(a)+X(a+y))/2,315,f'{y/1e9:.2f}',ink if c==gold else 'white',17,700,'middle')
  if c!=gold:t((X(a)+X(a+y))/2,360,key,c,15,600,'middle')
  else:t((X(a)+X(a+y))/2,360,'最多',ink,15,600,'middle')
  a+=y
 t(24,395,'金色为送达第二个实例的上限。它若更少，红色就等量增加。红色不等于能省掉的字节。',gray,15)
 f.line(24,417,1052,417)
 t(24,452,'若要在 1 Gbps 传完同一批输入，还要维持原完工时间',ink,19,700)
 for i,(name,v,c) in enumerate([('理想链路可传',base.span_s*1e9/8,green),('只保留红色',r,red),('只保留蓝色',minimal,'#528597')]):
  z=481+40*i;x0=211;w=v/1e9*1.04
  t(24,z+15,name,ink,16,500)
  f.box(x0,z,w,19,c);t(x0+w+13,z+16,f'{v/1e9:.2f} GB',c,16,700)
 xx=211+base.span_s/8*1.04;f.line(xx,476,xx,588,ink,1.4,'3 4')
 t(24,618,'链路按独占满速、零其他开销计算。两个极端都超过预算。压缩、改路径或放宽目标会改变这项条件。',gray,15)
 f.finish(b,folder,'eight_floor')
if __name__=='__main__':
 with sync_playwright() as w:
  b=w.chromium.launch(headless=True);run(Path(sys.argv[1]),b);b.close()