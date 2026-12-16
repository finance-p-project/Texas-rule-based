import unittest,tempfile,random
from pathlib import Path
import numpy as np
from holdem_common import Hand,new_deal,BOTS,play_hand
from .model import *
from .run import rng_bundle,save_checkpoint,load_checkpoint,budget_change

class Tests(unittest.TestCase):
    def test_encoders_and_mask(self):
        for mode,(shared,team,private) in CONFIG.items():
            h=Hand(new_deal(random.Random(42)),(private,private))
            o=h.observe();x=encode(o,private)
            self.assertEqual(x.shape,(DIM,))
            self.assertEqual(int(x[:52].sum()),2)
            self.assertEqual(int(x[192:296].sum()),4 if private else 0)
            self.assertEqual(bool(np.any(x[309:])),private)
            l=Learner(mode,42)
            self.assertEqual(len(l.nets),1 if shared else 3)
            for _ in range(10):
                a=l.snapshot().act(o,o["legal"],random.Random(_))
                self.assertTrue(o["legal"][a])
    def test_hidden_card_invariance(self):
        from holdem_common import Deal
        d=new_deal(random.Random(42))
        for private in (False,True):
            h=Hand(d,(private,private));p=h.to_act;other=[i for i in range(6) if i//3!=p//3]
            holes=list(d.holes);holes[other[0]],holes[other[1]]=holes[other[1]],holes[other[0]]
            modified=Hand(Deal(holes,d.board[::-1],d.order),(private,private))
            np.testing.assert_array_equal(encode(h.observe(),private),encode(modified.observe(),private))
    def test_rewards(self):
        for mode,(shared,team,private) in CONFIG.items():
            l=Learner(mode,42)
            l.paths=[[(np.zeros(DIM,np.float32),(True,True,True,True),1)] for _ in range(3)]
            l.end_hand(0,{"done":True,"profit":[100,-20,-20,-20,-20,-20]})
            rewards=[sample[3] for n in l.nets for sample in n.samples]
            self.assertEqual(rewards,[10,10,10] if team else [50,-10,-10])
    def test_gradient(self):
        z=np.array([[.2,-.1,.3,-.4],[.6,.2,-.3,.4]],np.float64)
        a=np.array([0,1]);old=np.array([.15,.65]);adv=np.array([.8,-1.2])
        def soft(z):
            p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
        def obj(z):
            p=soft(z);r=p[np.arange(2),a]/old
            return np.mean(np.minimum(r*adv,np.clip(r,.8,1.2)*adv)-ENTROPY*(p*np.log(p)).sum(1))
        grad,*_=logit_gradient(soft(z),a,old,adv)
        eps=1e-6
        for i,j in np.ndindex(z.shape):
            zp=z.copy();zm=z.copy();zp[i,j]+=eps;zm[i,j]-=eps
            self.assertAlmostEqual(grad[i,j],(obj(zp)-obj(zm))/(2*eps),places=6)
    def test_learning_and_checkpoint(self):
        for mode in MODES:
            l=Learner(mode,42);before=l.snapshot()
            d,own,opp,choice,shuffle=rng_bundle()
            for i in range(64):play_hand((l,BOTS["random"]()),new_deal(d),(own,opp))
            l.learn(shuffle,3e-4)
            for n,b in zip(l.nets,before.actors):
                self.assertTrue(any(not np.array_equal(x,y) for x,y in zip(n.actor,b)))
                self.assertTrue(any(np.any(x) for x in n.critic[2:]))
            with tempfile.TemporaryDirectory() as t:
                path=Path(t)/"cp.npz";s=l.snapshot();config={"test":True}
                save_checkpoint(path,l,s,[s],(d,own,opp,choice,shuffle),{"config":config})
                restored,latest,pool,rr,meta=load_checkpoint(path,mode,config)
                for n,m in zip(l.nets,restored.nets):
                    for key in ("actor","critic","am","av","cm","cv"):
                        for a,b in zip(getattr(n,key),getattr(m,key)):np.testing.assert_array_equal(a,b)
                    self.assertEqual(n.t,m.t)
                self.assertEqual(d.random(),rr[0].random());self.assertEqual(shuffle.random(),rr[4].random())
                policy_path=Path(t)/"p.npz";save_policy(policy_path,s)
                o=Hand(new_deal(random.Random(42)),(l.share,l.share)).observe()
                self.assertEqual(s.act(o,o["legal"],random.Random(7)),load_policy(policy_path).act(o,o["legal"],random.Random(7)))
    def test_budget(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);self.assertEqual(budget_change(r,"pilot/A",300),300)
            self.assertEqual(budget_change(r,"main/A",1000000),1000300)
            with self.assertRaises(RuntimeError):budget_change(r,"bad",6000000)

if __name__=="__main__":unittest.main()
