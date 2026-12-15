"""NumPy PPO-Clip with hand-terminal Monte Carlo returns; no privileged input.
Adapted from our PR #10; adds a four-action head, legal mask and entropy bonus.
"""
import math
from pathlib import Path
import numpy as np
from holdem_common import BB
from holdem_common.hand_rank import rank_hand

# E/F order follows merged PR #11 (E shares; F does not).
CONFIG = {
    "A": (False, False, False),
    "B": (False, False, True),
    "C": (True, True, False),
    "D": (True, True, True),
    "E": (False, True, True),
    "F": (False, True, False),
}
MODES = tuple(CONFIG)
DIM = 335
N_ACTIONS = 4
HIDDEN = 32
CLIP = 0.2
EPOCHS = 4
MINIBATCH = 512
ENTROPY = 0.01
FORMAT = "ppo-common-v1"

def card_features(x, start, hole, board):
    """Observable rank/suit summary plus exact made-hand category, not an action rule."""
    a, b = hole
    hi, lo = sorted((a // 4 + 2, b // 4 + 2), reverse=True)
    x[start:start+4] = (hi/14, lo/14, float(hi == lo), float(a % 4 == b % 4))
    if board:
        x[start+4+rank_hand(tuple(hole)+tuple(board))[0]] = 1

def encode(obs, share):
    """Actual card identities plus public betting/history; never uses all_holes."""
    x = np.zeros(DIM, dtype=np.float32)
    hole, board, p = obs["hole"], obs["board"], obs["player"]
    for c in hole: x[c] = 1
    for c in board: x[52+c] = 1
    x[104+obs["street"]] = 1
    x[108:116] = (obs["pot"]/600, obs["bet"]/100, obs["to_call"]/100,
                  obs["raise_cost"]/600, obs["last_raise"]/100, obs["position"]/5,
                  (6-sum(obs["folded"]))/6, sum(obs["all_in"])/6)
    x[116:120] = obs["legal"]
    order = obs["order"]
    pos = obs["position"]
    relative = order[pos:] + order[:pos]
    last = [None] * 6
    for player, street, action, chips in obs["history"]:
        last[player] = (action, chips)
    mates = []
    for j, other in enumerate(relative):
        k = 120+j*12
        same = (other//3 == p//3)
        x[k:k+7] = (same, not obs["folded"][other], obs["all_in"][other],
                     obs["stack"][other]/100, obs["street_bet"][other]/100,
                     obs["total_bet"][other]/100, (other%3)/2)
        if last[other] is not None:
            act, paid = last[other]
            x[k+7+act] = 1
            x[k+11] = paid/100
        if same and other != p: mates.append(other)
    card_features(x, 296, hole, board)
    if share:
        mate_holes = obs["mate_holes"]
        if mate_holes is None: raise ValueError("sharing team got no teammate cards")
        for j, other in enumerate(mates):
            cards = mate_holes[other]
            for c in cards: x[192+j*52+c] = 1
            card_features(x, 309+j*13, cards, board)
    return x

def init_params(rng, out):
    return [
        rng.normal(0, 1/math.sqrt(DIM), (DIM,HIDDEN)).astype(np.float32),
        np.zeros(HIDDEN,np.float32),
        np.zeros((HIDDEN,out),np.float32),
        np.zeros(out,np.float32),
    ]

def probs(params, x, legal):
    w,b,v,c = params
    h=np.tanh(x@w+b)
    logits=np.where(legal,h@v+c,-np.inf)
    p=np.exp(logits-logits.max(axis=-1,keepdims=True))
    p/=p.sum(axis=-1,keepdims=True)
    return h,p

def values(params, x):
    w,b,v,c=params
    h=np.tanh(x@w+b)
    return h,(h@v+c).reshape(-1)

def adam(params, grads, m, v, step, lr):
    norm=math.sqrt(sum(float((g*g).sum()) for g in grads))
    scale=min(1.0,5/max(norm,1e-8))
    for i,(p,g) in enumerate(zip(params,grads)):
        g=g*scale
        m[i]*=.9; m[i]+=.1*g
        v[i]*=.999; v[i]+=.001*(g*g)
        p+=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)

def logit_gradient(p, actions, oldp, adv, entropy_coef=ENTROPY):
    """Gradient ascent of PPO clipped surrogate + entropy; illegal probabilities = zero."""
    i=np.arange(len(actions))
    ratio=p[i,actions]/np.maximum(oldp,1e-8)
    clipped=((adv>0)&(ratio>1+CLIP))|((adv<0)&(ratio<1-CLIP))
    grad=-p.copy(); grad[i,actions]+=1
    grad*=np.where(clipped,0,ratio*adv)[:,None]
    logp=np.log(np.maximum(p,1e-30))
    entropy=-(p*logp).sum(axis=1,keepdims=True)
    grad-=entropy_coef*p*(logp+entropy)
    return grad/len(actions), float(entropy.mean()), float(clipped.mean())

class Net:
    def __init__(self,rng):
        self.actor=init_params(rng,N_ACTIONS); self.critic=init_params(rng,1)
        self.am=[np.zeros_like(a) for a in self.actor]; self.av=[np.zeros_like(a) for a in self.actor]
        self.cm=[np.zeros_like(a) for a in self.critic]; self.cv=[np.zeros_like(a) for a in self.critic]
        self.t=0; self.samples=[]
    def learn(self,rng,lr):
        if not self.samples: return 0.,0.,0
        xs, masks, acts, returns=zip(*self.samples)
        x=np.stack(xs); mask=np.asarray(masks,bool); a=np.asarray(acts,int); r=np.asarray(returns,np.float32)
        _,old=probs(self.actor,x,mask); oldp=old[np.arange(len(a)),a].copy()
        _,v=values(self.critic,x); adv=r-v
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        es=[];cs=[]
        for _ in range(EPOCHS):
            perm=rng.permutation(len(a))
            for start in range(0,len(a),MINIBATCH):
                j=perm[start:start+MINIBATCH]; xx=x[j]
                h,p=probs(self.actor,xx,mask[j])
                dz,ent,clip=logit_gradient(p,a[j],oldp[j],adv[j])
                dh=(dz@self.actor[2].T)*(1-h*h)
                ag=[xx.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
                vh,val=values(self.critic,xx)
                ve=(r[j]-val)[:,None]/len(j)
                vd=(ve@self.critic[2].T)*(1-vh*vh)
                cg=[xx.T@vd,vd.sum(0),vh.T@ve,ve.sum(0)]
                self.t+=1
                adam(self.actor,ag,self.am,self.av,self.t,lr)
                adam(self.critic,cg,self.cm,self.cv,self.t,lr)
                es.append(ent);cs.append(clip)
        n=len(a);self.samples.clear()
        if not all(np.isfinite(v).all() for v in self.actor+self.critic):
            raise FloatingPointError("non-finite model")
        return float(np.mean(es)),float(np.mean(cs)),n

class FrozenPolicy:
    """Official act interface; inference uses only the Actor and engine-supplied RNG."""
    def __init__(self,mode,actors):
        self.mode=mode; self.shared,_,self.share=CONFIG[mode]; self.actors=actors
    def begin_hand(self): pass
    def act(self,obs,legal,rng):
        index=0 if self.shared else obs["member"]
        x=encode(obs,self.share)
        _,p=probs(self.actors[index],x,np.asarray(legal,bool))
        return rng.choices(range(N_ACTIONS),weights=p.tolist(),k=1)[0]

class Learner:
    def __init__(self,mode,seed):
        self.mode=mode;self.shared,self.team_reward,self.share=CONFIG[mode]
        rng=np.random.default_rng(seed)
        self.nets=[Net(rng) for _ in range(1 if self.shared else 3)]
        self.begin_hand()
    def begin_hand(self): self.paths=[[] for _ in range(3)]
    def act(self,obs,legal,rng):
        member=obs["member"];net=self.nets[0 if self.shared else member]
        x=encode(obs,self.share)
        _,p=probs(net.actor,x,np.asarray(legal,bool))
        a=rng.choices(range(N_ACTIONS),weights=p.tolist(),k=1)[0]
        self.paths[member].append((x,tuple(legal),a))
        return a
    def end_hand(self,team,result):
        if not result["done"]: raise ValueError("not terminal")
        profits=result["profit"][team*3:team*3+3]
        for i,path in enumerate(self.paths):
            r=sum(profits)/(3*BB) if self.team_reward else profits[i]/BB
            self.nets[0 if self.shared else i].samples.extend((x,m,a,r) for x,m,a in path)
        self.begin_hand()
    def learn(self,rng,lr):
        out=[n.learn(rng,lr) for n in self.nets]
        count=sum(o[2] for o in out)
        return (sum(o[0]*o[2] for o in out)/max(1,count),
                sum(o[1]*o[2] for o in out)/max(1,count),count)
    def snapshot(self):
        return FrozenPolicy(self.mode,[[p.copy() for p in n.actor] for n in self.nets])

def actor_arrays(policy,prefix="actor"):
    return {f"{prefix}_{i}_{j}":p for i,net in enumerate(policy.actors) for j,p in enumerate(net)}

def read_actors(data,mode,prefix="actor"):
    return [[data[f"{prefix}_{i}_{j}"].copy() for j in range(4)]
            for i in range(1 if CONFIG[mode][0] else 3)]

def save_policy(path,policy,metadata=None):
    import json, os
    path=Path(path); tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        np.savez(f,mode=policy.mode,format=FORMAT,metadata=json.dumps(metadata or {}),**actor_arrays(policy))
    os.replace(tmp,path)

def load_policy(path):
    with np.load(path,allow_pickle=False) as d:
        if d["format"].item()!=FORMAT:raise ValueError("incompatible policy")
        mode=d["mode"].item()
        return FrozenPolicy(mode,read_actors(d,mode))
