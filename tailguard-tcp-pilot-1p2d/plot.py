"""Render the synchronized per-second evidence in nonoverlapping 10s bins."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
plt.rcParams.update({"font.size":10,"text.color":"#122d45","axes.labelcolor":"#122d45",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#cfdbe3","xtick.color":"#526b7f","ytick.color":"#526b7f"})
fig,axes=plt.subplots(5,2,sharex=True,sharey="row",figsize=(11,8.4))
fig.subplots_adjust(top=.84,left=.14,right=.97,bottom=.09,hspace=.27,wspace=.1)
fig.text(.055,.942,"KV delivery and decode activity",fontsize=19,weight="bold")
fig.text(.055,.904,"1P2D   /   32 closed-loop sessions   /   10-second bins   /   Both decode instances combined",color="#526b7f")
labels=["P waiting\nrequests","D waiting for KV\nrequests","TCP payload\nGbps","Decode batch\nrequests / step","Output\ntokens / s"]
def read(arm,name):
    with (root/arm/name).open() as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
for col,(arm,color,cap) in enumerate([("A","#08796e",5),("B","#b14a24",1)]):
    s=read(arm,"seconds.csv")
    q=read(arm,"queues.csv")
    values=[[] for _ in labels]
    for i in range(0,300,10):
        def avg(k):
            return mean(x[k] for x in q[i:i+10])
        def rate(k):
            return mean(x["D0_"+k]+x["D1_"+k] for x in s[i:i+10])
        stats=[avg("P0_wait_s"),avg("D0_kv_wait_s")+avg("D1_kv_wait_s"),
               avg("payload_bytes")*8e-9,rate("tokens")/rate("steps") if rate("steps") else float("nan"),
               rate("tokens")]
        for row,v in zip(values,stats):
            row.append(v)
    for j,(vals,label) in enumerate(zip(values,labels)):
        ax=axes[j,col]
        if j==0:
            ax.set_title(f"{arm}    {cap} Gbps",color=color,weight="bold",loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e4ebef",linewidth=.7)
        ax.bar(range(5,300,10),vals,width=9.4,color=color,alpha=.88)
        if col==0:
            ax.set_ylabel(label,rotation=0,ha="right",va="center",labelpad=10)
        ax.set_xlim(0,300)
        ax.set_xticks(range(0,301,60))
        ax.set_ylim(bottom=0)
        ax.tick_params(length=0,pad=5)
        if j==4:
            ax.set_xlabel("Observation time (s)")
fig.savefig(root/"timeline.png",dpi=150)
