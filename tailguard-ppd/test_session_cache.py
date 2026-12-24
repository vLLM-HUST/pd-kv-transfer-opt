"""CPU contracts. Run with python -B tailguard-ppd/test_session_cache.py."""
from session_cache import History, PAGE, tags, buffers
from unittest import TestCase,main


class CacheTests(TestCase):
    def test_switch(self):
        h=History()
        a=list(range(PAGE+37))
        y=[7,8,9]
        p,d=h.plan('test',a,y,True,{})
        self.assertFalse(any(h.saved.values()))
        h.commit(p,d)
        b=a[:-1]+[8]*100
        p,d=h.plan('test',b,y,False,{})
        self.assertEqual(d['tg_resume'],len(a)-1)
        h.commit(p,d)
        c=b[:-1]+[4]*20
        p,d=h.plan('test',c,y,True,{})
        self.assertEqual(p['tg_resume'],len(a)-1)
        self.assertFalse(d['tg_resume'])
        self.assertEqual(h.plan('test',c,y,False,{})[1]['tg_resume'],len(b)-1)
        self.assertEqual(h.plan('other',c,y,False,{})[1]['tg_resume'],0)
        c[PAGE-1]+=1
        self.assertEqual(h.plan('test',c,y,False,{})[1]['tg_resume'],0)

    def test_continuation(self):
        h=History()
        a=list(range(1024))
        h.commit(*h.plan('x',a,a,True,{}))
        b=a+a+a
        self.assertEqual(h.plan('x',b,a,False,{})[1]['tg_resume'],2047)
        self.assertEqual(h.plan('x',b,a,True,{})[0]['tg_resume'],1023)

    def test_eviction(self):
        class Pool:
            tp_rank=0
            grouped_block_size=[PAGE]*4
            @property
            def token_database(self):return self
            def prepare_value(self,start,end,ids,kv_cache_group_id,block_id):
                assert ids[start//PAGE]==block_id
                return [1],[20971520 if not kv_cache_group_id else 1],block_id
        a=list(range(3*PAGE+1))
        table=tags('x',a,[PAGE,2*PAGE,3*PAGE,len(a)])
        for n in (3*PAGE,len(a)):
            kv=[[1,2,3,4]]*4
            def objs(hbm):
                return list(buffers(Pool(),kv,n,table[n],list(table.values()),hbm))
            self.assertEqual(objs(0)[2:],objs(2*PAGE))
            self.assertEqual(len(objs(0)),3+(n+PAGE-1)//PAGE)
            self.assertEqual(len({e[0] for e in objs(0)}),len(objs(0)))


if __name__=='__main__':
    main()
