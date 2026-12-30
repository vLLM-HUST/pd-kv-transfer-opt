"""Only the first input and session identity determine the static route."""
from collections import Counter
from .common import CFG


class Policy:
    engine=None
    def __init__(self,c):
        self.start("none","A",0)

    def start(self,arm,mode,origin):
        self.arm,self.mode,self.origin=arm,mode,origin
        self.sessions={}
        self.actions=Counter()
        self.rotation=Counter()

    def choose(self,x,stamp):
        sid=x["sid"]
        turn=x["turn"]
        mode=self.mode
        if turn==1:
            assert sid not in self.sessions
            long=x["n"]>=CFG["cutoff"]
            # E distributes each input class in arrival order, with offset
            # two for long sessions. No knowledge of outputs or future turns.
            loc=(self.rotation[long]+2*long)%4
            self.rotation[long]+=1
            lane=hash(sid)%2
            if mode=="E":
                lane,owner=loc%2,"P" if loc<2 else "D"
            else:
                owner="P" if long and mode=="D" else "D"
            prev,ctx=0,0
        else:
            prev,ctx,lane,long,owner=self.sessions[sid]
        assert ctx==x["history"] and prev+1==turn and x["n"]>ctx
        if mode=="probe":
            lane,owner=x["lane"]%2,("P" if x["lane"]>=2 else "D")
            local=x["local"]
            assert local or owner=="D"
        else:
            assert mode in list("ABCDE")
            local=(mode=="E" or (mode!="A" and turn>1) or (long and mode in ("C","D")))
        self.sessions[sid]=(turn,x["n"]+x["y"],lane,long,owner)
        path=owner if local else "PD"
        self.actions[path]+=1
        return dict(turn=turn,ctx=ctx,lane=lane,local=local,long=long,path=path,
                    dest=owner+str(lane),target=x["y"],added=x["n"]-ctx)
