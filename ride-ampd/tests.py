"""CPU tests. No production model or connected hardware required."""
from collections import Counter
import itertools
import random
import unittest
try:
    from policy import Window, Model, choose, reorder, Coordinator
except ImportError:
    from ride_ppd.policy import Window, Model, choose, reorder, Coordinator

cfg=dict(window_s=10,ttft_ms=350,itl_ms=40,alpha=.9,beta=.85,w=3,
         route_seed=42,slots=['P0','P1','D0','D1'])

def make(i,ms=10,enq=0,post=0):
    return dict(id=i,post=post,enq=enq,pre=ms,hist=0,add=ms)

class Cases(unittest.TestCase):
    def setUp(self):
        self.model=Model(dict(pre={0:{0:0,500:500},500:{0:50,500:550}},
                                history={0:0,500:250},increment={0:0,500:500}))
        self.stats=dict(P0=[1,316],P1=[1,316],D0=[1,35])
        self.q={'P0':[],'P1':[],'D0':[]}
    def pick(self):
        return choose(dict(hist=50,add=10),'D0',['P1','P0'],self.q,self.stats,cfg,self.model)
    def test_order_and_inclusive(self):
        self.stats['D0'][1]=34
        self.assertEqual(self.pick()[:2],('D0','itl'))
        self.stats['P0'][1]=315
        self.assertEqual(self.pick()[:2],('P0','ttft'))
        self.stats['P1'][1]=315
        self.assertEqual(self.pick()[:2],('P1','ttft'))
    def test_cost(self):
        self.q['P0']=[make(0,25)]
        j,r,c=self.pick()
        self.assertEqual((j,r),('D0','cost'))
        self.assertEqual([c[u]['total'] for u in ('D0','P0','P1')],[15,75,50])
        self.q['D0']=[make(0,26),make(1,15)]
        self.assertEqual(self.pick()[0],'P1')
        self.q['P1']=[make(0,450)]
        self.q['D0']=[make(0,100)]
        self.assertEqual(self.pick()[0],'P0')
        with self.assertRaises(ValueError):self.model.pre(0,600)
    def test_graph_padding(self):
        m=Model(dict(graphs=[8,16],max_take=16,pre={'0':{'8':5,'16':9},'100':{'8':7,'16':13}}))
        self.assertEqual(m.pre(50,8,True),6)
        self.assertEqual(m.pre(50,8,False),11)
        self.assertEqual(m.pre(0,9,True),5)
        self.assertEqual(m.pre(0,9,False),9)
        with self.assertRaises(ValueError):m.pre(1,16)

    def test_window(self):
        w=Window(10)
        w.observe(1,1_000_000)
        w.observe(2,9_000_000)
        self.assertEqual(w.read(10**10),[2,5])
        self.assertEqual(w.read(10**10+1),[1,9])
        self.assertEqual(w.read(10**10+2),[0,0])
    def test_memory_binding(self):
        c=Coordinator(cfg,self.model,'ampd')
        x=dict(sid='a',turn=1,n=10,y=3,history=0,id='r')
        self.assertEqual(c.admit(x,0,dict(D0={'usage':.5},D1={'usage':.2}))[1]['dest'],'D1')
        self.assertEqual(c.admit(dict(x,turn=2,n=15,history=13),20,{})[1]['dest'],'D1')
    def test_bound_and_commit(self):
        q=[make('big',100),make('a'),make('b'),make('outside')]
        for i in range(3):
            r,log=reorder(q,0,3,25)
            self.assertNotEqual(r['id'],'big')
            self.assertEqual(next(t['post'] for t in q if t['id']=='big'),i+1)
            q.append(make('new'+str(i)))
        # A protected item can still have a predecessor from the committed
        # permutation. Its rank before the pop must never get worse.
        self.assertEqual(q[1]['id'],'big')
        self.assertNotEqual(reorder(q,0,3,25)[0]['id'],'big')
        self.assertEqual(reorder(q,0,3,25)[0]['id'],'big')
        q=[make(1),make(2),make(3)]
        self.assertEqual(reorder(q,0,3,350)[1]['order'],(0,1,2))
    def test_oracle(self):
        g=random.Random(912)
        for _ in range(1000):
            n=g.randint(1,6)
            q=[make(k,g.randint(1,249),g.randint(0,220)*10**6,g.randrange(4)) for k in range(n)]
            ref=[x.copy()for x in q]
            def cost(p):
                return sum(220-p[i]['enq']/1e6+sum(x['pre'] for x in p[:i+1])<=350 for i in range(len(p)))
            choices=[p for p in itertools.permutations(ref[:3])
                     if all(x['post']<3 or i<=x['id'] for i,x in enumerate(p))]
            opt=max(choices,key=cost)
            first,info=reorder(q,220*10**6,3,350)
            self.assertEqual([a['id']for a in [first]+q],[x['id']for x in list(opt)+ref[3:]])
            self.assertEqual(info['score'],cost(opt))

if __name__=='__main__':unittest.main(verbosity=2)
