from dataclasses import dataclass
from math import log1p
MODES=tuple('ABCDEF')
ACTION_DIM=4
PUBLIC_DIM=161
LOCAL_DIM=317
CENTRAL_DIM=317
SIGNAL_DIM=8

@dataclass(frozen=True)
class PolicyInput:
    mode: str
    local_index: int
    local: tuple
    central: tuple
    mask: tuple

def cards(cs):
    v=[0.]*52
    for c in cs:
        if type(c) is not int or not 0<=c<52: raise ValueError('invalid card')
        v[c]=1.
    return tuple(v)

def encode(o,legal,mode):
    if mode not in MODES or tuple(legal)!=tuple(o['legal']) or len(legal)!=4 or not legal[1]: raise ValueError('invalid mode/mask')
    p=o['player']; team=o['team']; member=o['member']
    assert team==p//3 and member==p%3
    own=list(range(3*team,3*team+3)); other=list(range(3*(1-team),3*(1-team)+3))
    mates=o['mate_holes']; shared=mode in 'BDE'
    if shared:
        if mates is None or set(mates)!=set(own)-{p}: raise ValueError('bad teammate info')
    elif mates is not None: raise ValueError('unexpected teammate info')
    counts=[[0]*4 for _ in range(6)]
    for q,street,a,paid in o['history']:
        counts[q][0 if a==0 else (1 if paid==0 else 2) if a==1 else 3]+=1
    bb=lambda x:log1p(x/2)/10
    public=[float(o['street']==s) for s in range(4)]+list(cards(o['board']))
    for q in own+other:
        chips=[o[k][q] for k in ('stack','street_bet','total_bet')]
        public += [x/600 for x in chips]+[bb(x) for x in chips]
        public += [float(x) for x in (o['folded'][q],True,q==p,q==o['order'][0],q==o['order'][1],q==o['order'][2])]
        public += [log1p(x)/5 for x in counts[q]]
    due=o['to_call']; stack=o['stack'][p]; ownbet=o['street_bet'][p]
    lo=ownbet+min(o['raise_cost'],stack) if legal[3] else 0
    hi=ownbet+stack if legal[3] else 0
    public += [o['pot']/600,bb(o['pot']),1/600,2/600,due/600,bb(due),lo/600,hi/600,log1p(1)/10]
    local=tuple(public)+cards(o['hole'])+tuple(v for q in own if q!=p for v in (cards(mates[q]) if shared else (0.,)*52))
    assert len(local)==LOCAL_DIM
    return PolicyInput(mode,0 if mode in 'CD' else member,local,(0.,)*CENTRAL_DIM,tuple(legal))
