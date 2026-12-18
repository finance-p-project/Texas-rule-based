import random,itertools
import numpy as np
from engine import *
from train import PPO
class RandomBot:
    def choose(self,x,legal,rng):return rng.choice(list(legal)),None
# Random actions and all-in / side pot paths, chip conservation.
for i in range(1500):
    r=play([RandomBot()]*6,[False,False,False,True,True,True],random.Random(i),random.Random(i+123),samples=0)
    assert sum(r['profit'])==0 and min(r['profit'])>=-100
# Side pots + uncalled refund: only eligible nonfolded seats can win.
h=[[48,49],[44,45],[40,41],[36,37],[32,33],[28,29]];b=[0,5,10,15,20]
p,ps=settle([20,50,80,80,0,0],[False,False,False,True,True,True],h,b,list(range(6)))
assert sum(p)==230 and p[3]==0 and p[0]<=80 and p[2]>=60
# Short raise doesn't reopen action, cumulative full raise does.
s=[90]*6;sp=[10]*6;f=[False]*6
assert 7 not in legal_actions(0,s,sp,12,5,{0:10},f,60)
assert 7 in legal_actions(0,s,sp,15,5,{0:10},f,60)
# Private data leakage checks: swapping unseen opponent cards never changes observation.
fold=[False]*6;stack=[100]*6;paid=[0]*6;order=list(range(6));legal={1:0,2:2};board=b[:3]
def obs(holes,share):return observe(0,1,board,holes,fold,stack,paid,paid,0,2,order,[],legal,share,4,{})
h2=[x.copy() for x in h];h2[3],h2[4]=h2[4],h2[3]
assert np.array_equal(obs(h,False),obs(h2,False)) and np.array_equal(obs(h,True),obs(h2,True))
h3=[x.copy() for x in h];h3[1],h3[2]=h3[2],h3[1]
assert np.array_equal(obs(h,False),obs(h3,False)) and not np.array_equal(obs(h,True),obs(h3,True))
assert np.all(obs(h,False)[206:]==0) and len(obs(h,True))==DIM
# PPO update smoke.
p=PPO();x=obs(h,True);a,info=p.choose(x,legal,random.Random(1));p.collect([info],1.0);assert np.all(np.isfinite(p.update()))
print('PASS: 1500 random games, side-pot, reopen, privacy and PPO update')
