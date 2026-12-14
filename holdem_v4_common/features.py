"""V4 observation encoder; no game-engine implementation."""
import random, math, hashlib
from collections import Counter
import numpy as np
from holdem_common.hand_rank import rank_hand, strength
from holdem_common.engine import BB
NAMES=("Fold","Check/Call","Pot raise","All-in")
MODES={'A': (False, False, False), 'B': (False, True, False), 'C': (True, False, True), 'D': (True, True, True), 'E': (False, True, True), 'F': (False, False, True)}
def card_features(hole,board):
    hi,lo=sorted((c//4+2 for c in hole),reverse=True)
    r=rank_hand(hole+board) if board else (int(hi==lo),hi,lo)
    cards=hole+board; ranks={c//4+2 for c in cards}; ranks|={1} if 14 in ranks else set()
    flush=max(Counter(c%4 for c in cards).values())/5
    straight=max(len(ranks & set(range(t-4,t+1))) for t in range(5,15))/5
    return [r[0]/8,*[(r[i] if i<len(r) else 0)/14 for i in range(1,6)],hi/14,lo/14,float(hi==lo),float(hole[0]%4==hole[1]%4),flush,straight,strength(hole,board)/4]

# 52 own + 52 public + 4 street + 12 public scalars + 6*12 player features
# + 13 own hand features + 1 equity + 2*(52+13+1) teammate features = 338.
DIM=338

def equity(p,holes,board,folded,share,samples,cache):
    if samples<=0:return 0.0
    active=tuple(q for q in range(6) if not folded[q]); mates=tuple(q for q in range(6) if q!=p and q//3==p//3)
    known={p:holes[p]}
    if share:known.update({q:holes[q] for q in mates})
    key=(p,tuple(board),active,share)
    if key in cache:return cache[key]
    # Deterministic local sampling from permitted observations, never true opponent cards or future board.
    material=repr((tuple(board),sorted((q,tuple(v)) for q,v in known.items()),active,samples)).encode()
    rng=random.Random(int.from_bytes(hashlib.blake2b(material,digest_size=8).digest(),'little'))
    dead=set(board)|{c for h in known.values() for c in h}; pool=[c for c in range(52) if c not in dead]
    unknown=[q for q in active if q not in known]; nboard=5-len(board); score=0.
    for _ in range(samples):
        deal=rng.sample(pool,nboard+2*len(unknown)); b=board+deal[:nboard]; h=dict(known)
        for i,q in enumerate(unknown):h[q]=deal[nboard+2*i:nboard+2*i+2]
        ranks={q:rank_hand(h[q]+b) for q in active}; best=max(ranks.values())
        if ranks[p]==best:score+=1/sum(v==best for v in ranks.values())
    cache[key]=score/samples;return cache[key]

def observe(p,street,board,holes,folded,stack,paid,sp,bet,last_raise,order,hist,legal,share,samples,cache):
    x=np.zeros(DIM,dtype=np.float32);x[holes[p]]=1;x[np.asarray(board,dtype=int)+52]=1;x[104+street]=1
    pot=sum(paid);owe=max(0,bet-sp[p]);pos=order.index(p)
    x[108:120]=[pot/600,bet/100,owe/100,last_raise/100,stack[p]/100,owe/max(1,pot+owe),min(20,stack[p]/max(1,pot))/20,pos/5,float(pos==0),float(pos==1),float(pos==2),sum(not f for f in folded)/6]
    k=120
    for q in order[pos:]+order[:pos]:
        x[k:k+8]=[not folded[q],q//3==p//3,stack[q]/100,paid[q]/100,sp[q]/100,float(stack[q]==0),sum(h[0]==q for h in hist)/40,sum(h[0]==q and h[2]>=2 for h in hist)/20]
        # Four street summaries: signed last action magnitude (fold=-1, check=0, call/raise normalized).
        for who,st,a,amt in hist:
            if who==q:x[k+8+st]=-1 if a==0 else amt/100
        k+=12
    x[k:k+13]=card_features(holes[p],board);k+=13
    x[k]=equity(p,holes,board,folded,share,samples,cache);k+=1
    if share:
        for q in sorted(q for q in range(6) if q!=p and q//3==p//3):
            x[k+np.asarray(holes[q])]=1;x[k+52:k+65]=card_features(holes[q],board)
            if not folded[q]:x[k+65]=equity(q,holes,board,folded,True,samples,cache)
            k+=66
    assert DIM==338
    return x

def raw_observation(p,street,board,holes,folded,stack,paid,sp,bet,last_raise,order,hist,legal,share):
    return dict(player=p,player_id=p%3,team=p//3,street=street,board=list(board),
                holes=[list(h) if q==p or (share and q//3==p//3) else None for q,h in enumerate(holes)],
                folded=list(folded),stack=list(stack),paid=list(paid),street_paid=list(sp),
                bet=bet,last_raise=last_raise,order=list(order),history=list(hist),share=share,
                legal=dict(legal))

def encode_observation(obs,samples=8,cache=None):
    return observe(obs['player'],obs['street'],obs['board'],obs['holes'],obs['folded'],
                   obs['stack'],obs['paid'],obs['street_paid'],obs['bet'],obs['last_raise'],
                   obs['order'],obs['history'],obs['legal'],obs['share'],samples,{} if cache is None else cache)

class RuleBot:
    def choose(self,x,legal,rng):
        eq=float(x[205]); potodds=float(x[113]); owe=float(x[110]); strong=float(x[192])
        # Fixed heuristic with mild randomization, not an optimal poker player.
        if owe and eq+0.05<potodds and rng.random()<.9:return 0,None
        if eq>.55 or strong>=.5:
            options=[a for a in (2,3) if a in legal]
            if options and rng.random()<.65:return options[0],None
        if not owe and rng.random()<.06:
            options=[a for a in (2,) if a in legal]
            if options:return options[0],None
        return 1,None

