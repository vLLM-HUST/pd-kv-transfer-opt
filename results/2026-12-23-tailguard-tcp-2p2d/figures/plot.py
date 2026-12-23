import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
import numpy as np
root=Path(__file__).resolve().parent
data=json.loads((root/'seconds.json').read_text())
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path'})
def font(b=False):
    p=Path('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc')
    if p.is_file():
        return FontProperties(fname=str(p))
    return FontProperties(family=['Noto Sans CJK SC','PingFang SC'],weight='bold' if b else 'normal')
ink='#132D43'; muted='#50667B';grid='#DCE5EB'
colors=['#0065AC','#C44E10']
fig=plt.figure(figsize=(13.6,8.2),facecolor='white')
def caption(x,y,text,sz=12,c=ink,b=False,align='left'):
    fig.text(x,y,text,fontsize=sz,color=c,fontproperties=font(b),ha=align,va='center')
caption(.083,.943,'不限速与 1 Gbps 下的输出吞吐变化',22,b=True)
caption(.083,.883,'2P2D   /   每组 200 条请求   /   输出均为 12,291 token   /   从正式投放开始计时',12,muted)
caption(.083,.805,'输出吞吐（token/s）',14,b=True)
caption(.083,.369,'累计输出（token）',14,b=True)
top=fig.add_axes([.083,.472,.864,.288])
bot=fig.add_axes([.083,.130,.864,.200])
for ax in [top,bot]:
    ax.set_xlim(0,252)
    ax.set_xticks(np.arange(0,241,30))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,linewidth=.85)
    ax.tick_params(length=0,pad=8,colors=muted,labelsize=12)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#AFBFCB')
top.set_ylim(0,90); top.set_yticks([0,20,40,60,80])
bot.set_ylim(0,13500);bot.set_yticks([0,4000,8000,12000]);bot.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.0f}'))
bot.set_xlabel('距正式投放的时间（秒）',fontproperties=font(),fontsize=12,labelpad=8,color=muted)
end=[];rates=[]
for j,a in enumerate('HL'):
    r=data[a]; n=np.array(r['n']); t=r['ns']*1e-9
    assert sum(n)==12291 and len(n)==int(np.ceil(t))
    end.append(t)
    x=np.arange(len(n)+1,dtype=float);x[-1]=t
    c=np.r_[0,np.cumsum(n)]
    # The final partial second is included at the exact completion time.
    left=np.maximum(np.floor(x-10).astype(int),0)
    rate=(c[1:]-c[left[1:]])/(x[1:]-x[left[1:]])
    rate[-1]=r['final10']/10
    rates.append(c[-1]/t)
    col=colors[j]
    for ax in [top,bot]:
        ax.axvline(t,ls=(0,(3,4)),color=col,lw=1.05,alpha=.48,zorder=1)
    top.plot(x[10:],rate[9:],lw=2.3,c=col,solid_capstyle='round',zorder=3)
    bot.plot(x,c,lw=2.5,c=col,zorder=3)
    for ax,v in [(top,rate[-1]),(bot,c[-1])]:
        ax.scatter(t,v,s=62,c=col,ec='white',lw=1.25,zorder=6)
    top.text(t-1.3,85,f'{t:.1f} 秒结束',fontproperties=font(True),fontsize=11,color=col,ha='right',va='center')
    fx=[.397,.681][j]
    fig.add_artist(plt.Line2D([fx,fx+.026],[.805,.805],linewidth=3,color=col,solid_capstyle='round'))
    caption(fx+.034,.805,('不限速' if not j else '1 Gbps')+f'    整轮 {rates[j]:.2f} token/s',12,col,True)
bot.annotate('',xy=(end[0],5150),xytext=(end[1],5150),arrowprops=dict(arrowstyle='<->',color=ink,lw=1.3,shrinkA=2,shrinkB=2))
bot.text(sum(end)/2,6550,f'晚 {end[1]-end[0]:.2f} 秒完成',fontproperties=font(True),fontsize=12,ha='center',color=ink)
caption(.083,.025,'上图按客户端收到的 token 统计，每秒更新过去 10 秒的平均吞吐。两组分别在完成时停止计数，预热不计入。',10.5,muted)
for fmt in ('png','svg','pdf'):
    fig.savefig(root/('throughput.'+fmt),dpi=200)
