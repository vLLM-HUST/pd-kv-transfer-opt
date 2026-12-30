"""Redraw the report from checked CSVs (matplotlib >=3.8, CJK sans font)."""
import csv
import gzip
from pathlib import Path
from matplotlib import use
use('Agg')
from matplotlib import pyplot as pt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

root=Path(__file__).resolve().parents[1]/'results'/'2026-12-30-exp1-flex'
out=root/'figures'
out.mkdir(exist_ok=True)
fonts={s.name for s in fm.fontManager.ttflist}
font=next((s for s in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei','PingFang SC'] if s in fonts),None)
if not font:raise RuntimeError("Install a CJK sans font to redraw the Chinese labels")
pt.rcParams.update({'font.sans-serif':[font,'DejaVu Sans'],'axes.unicode_minus':False,
                    'text.color':'#1B3043','axes.labelcolor':'#30495f','font.size':10.5,'xtick.color':'#465a70',
                    'ytick.color':'#243d53','axes.spines.top':False,'axes.spines.right':False,
                    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
                    'xtick.major.size':0,'ytick.major.size':0})
colors=dict(A='#8294A2',B='#2669AC',C='#C57125',D='#067A66',E='#74529C')
names=['A   严格 PD','B   静态 PPD','C   长会话归 D','D   长会话归 P','E   四卡混部']

def read(name):
    p=root/'tables'/name
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return list(csv.DictReader(f))

def save(fig,name):
    fig.savefig(out/name,dpi=165,facecolor='white',metadata={'Software':'EXP1'})
    pt.close(fig)

def performance():
    data={r['arm']:r for r in read('overall.csv')}
    fig,axes=pt.subplots(2,3,figsize=(13.2,7.0))
    fig.subplots_adjust(left=.147,right=.98,bottom=.122,top=.785,wspace=.29,hspace=.56)
    fig.text(.031,.917,'同一批 100 个会话，五种执行方式',fontsize=19,weight='bold')
    fig.text(.031,.858,'每轮共生成 124,713 个 token。实心条和右侧数字为首测，黑色竖线为独立复测。',fontsize=11)
    for j,(key,label,fmt) in enumerate([('throughput','整批输出吞吐  ·  token/s','.1f'),
                                   ('ttft_s','平均首字延迟  ·  秒','.3f'),('tpot_ms','平均 TPOT  ·  毫秒','.2f')]):
        vals=[float(x[key]) for x in data.values()]
        for i,w in enumerate(['W1','W2']):
            ax=axes[i,j]
            ax.set_title(label if i==0 else '',fontsize=11.6,pad=11,loc='left',weight='bold')
            if j==1:
                ax.set_xscale('log')
                ax.set_xlim(.056,max(32,max(vals)*4))
                ticks=[.1,.3,1,3,10,30]
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
                ax.minorticks_off()
            else:
                ax.set_xlim(0,max(vals)*1.24)
                ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(axis='x',labelsize=9,pad=6)
            ax.set_ylim(4.53,-.55)
            ax.tick_params(axis='y',pad=10)
            ax.set_yticks(list(range(5)),names if not j else ['']*5)
            ax.grid(axis='x',color='#dae1e8',lw=.7)
            if j==0:
                ax.text(-.49,1.055,['W1  原始输入','W2  长短混合'][i],transform=ax.transAxes,
                        fontsize=11.5,weight='bold',color='#154977')
            for k,s in enumerate('ABCDE'):
                if w+s+'1' not in data:continue
                val=float(data[w+s+'1'][key])
                x0=.056 if j==1 else 0
                ax.barh(k,val-x0,left=x0,height=.52,color=colors[s])
                rep=w+s+'2'
                if rep in data:
                    x=float(data[rep][key])
                    ax.plot([x,x],[k-.357,k+.357],lw=1.8,color='#162a39')
                ax.annotate(format(val,fmt),(max(val,x) if rep in data else val,k),xytext=(7,0),textcoords='offset points',va='center',fontsize=10)
    fig.text(.031,.028,'首字延迟用对数刻度。TPOT 对有第二个输出的 451 条请求等权平均。吞吐包含到达间隔及末尾排空时间。',fontsize=10,color='#42596c')
    save(fig,'comparison.png')

def queue():
    rows=read('link_seconds.csv.gz')
    sessions=read('sessions.csv')
    fig,(a,b)=pt.subplots(2,1,figsize=(11.7,7.1),sharex=True)
    fig.subplots_adjust(left=.096,right=.97,top=.805,bottom=.134,hspace=.40)
    fig.text(.052,.915,'W2  ·  网络排队与会话完工进度',fontsize=18,weight='bold')
    handles=[Line2D([0],[0],color=colors[s],lw=3,label=n) for s,n in zip('ABCDE',names)]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.045,.901),ncol=5,frameon=False,columnspacing=1.8)
    last=max(float(x['arrival_s']) for x in sessions)
    for ax,title in [(a,'待发送 KV（GB）'),(b,'已完成会话数')]:
        ax.set_title(title,loc='left',pad=7,weight='bold',fontsize=11)
        ax.grid(axis='y',color='#d7e0e9',lw=.8)
        ax.axvline(last,color='#42596c',ls='--',lw=1)
    a.annotate('最后一个会话到达',xy=(last,.96),xycoords=('data','axes fraction'),xytext=(5,0),
               textcoords='offset points',va='top',fontsize=9,color='#42596c')
    for s in 'ABCDE':
        arm='W2'+s+'1'
        r=[x for x in rows if x['arm']==arm]
        if not r:continue
        if s!='E':
            a.step([int(x['t']) for x in r],[float(x['at_start_bytes'])/1e9 for x in r],where='post',
                   color=colors[s],lw=1.7,alpha=.9)
        ends=sorted(float(x['finish_s']) for x in sessions if x['arm']==arm)
        b.step([0]+ends,list(range(101)),where='post',color=colors[s],lw=1.9 if s!='E' else 1.35,alpha=.91)
    b.set_xlabel('从计划起点开始的时间（秒）',labelpad=6)
    b.set_xlim(left=0)
    a.set_ylim(-.12,8.75)
    fig.text(.042,.027,'首测轨迹。每秒初取样待发送字节，排除已经开始发送的请求。C、D 接近零，E 无跨端传输。',fontsize=9.8,color='#42596c')
    save(fig,'queue.png')

def pauses():
    rows=read('requests.csv.gz')
    if not any(r['arm']=='W2F1' for r in rows):return
    fig,axes=pt.subplots(1,2,figsize=(12,5.9))
    fig.subplots_adjust(left=.085,right=.97,bottom=.21,top=.706,wspace=.22)
    fig.text(.042,.91,'W2  ·  谁在等待下一枚 token？',fontsize=19,weight='bold')
    fig.text(.042,.845,'取每条请求最长的一次输出间隔。曲线越靠左，生成过程中遇到的最长停顿越短。',fontsize=10.8)
    palette={**colors,'F':'#34485B'}
    order='CEDF'
    labels={'C':names[2],'D':names[3],'E':names[4],'F':'F   同 D 的生成位置，全本地'}
    fig.legend(handles=[Line2D([0],[0],color=palette[s],lw=2.7,ls='--' if s=='F' else '-',
                              label=labels[s]) for s in order],loc='upper left',bbox_to_anchor=(.035,.83),
               ncol=4,frameon=False,columnspacing=1.7)
    for ax,key,title in zip(axes,['other','long'],['短输入会话','长输入会话']):
        for code in order:
            samples=sorted(float(r['max_gap_ms']) for r in rows if r['arm']=='W2'+code+'1'
                           and r['cohort']==key and int(r['out'])>1)
            n=len(samples)
            ax.step([0]+samples+[540],[0]+[j*100/n for j in range(1,n+1)]+[100],
                    lw=1.95,where='post',color=palette[code],ls='--' if code=='F' else '-')
        ax.set_title(f'{title}  ·  {n} 条请求',loc='left',fontsize=11.5,pad=7,weight='bold')
        ax.grid(axis='y',color='#dce3e9')
        ax.set_xlim(0,515)
        ax.set_ylim(-2,103)
        ax.set_yticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
        ax.set_xlabel('最长相邻输出间隔（毫秒）',labelpad=4)
    fig.text(.042,.045,'纵轴为最长间隔不超过给定时长的请求占比。图中采用首测，排除只生成 1 个 token 的请求。',fontsize=10,color='#42596c')
    save(fig,'pauses.png')

if __name__=='__main__':
    performance()
    queue()
    pauses()
