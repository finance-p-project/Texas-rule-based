"""Offline six-seat, 3v3 no-limit Hold'em. Integer chips, reset per hand."""
import random, math, hashlib
from collections import Counter
import numpy as np
from hand_rank import rank_hand, strength
START, SB, BB = 100, 1, 2
NAMES = ('Fold','Check/Call','Min raise','1/3 pot','1/2 pot','3/4 pot','Pot','All-in')
MODES = {'A':(False,False),'B':(False,True),'C':(True,False),'D':(True,True)}

def settle(paid, folded, holes, board, order):
    """Layered pots; folded contributions count, folded seats cannot win. Uncalled excess refunded."""
    payout=[0]*6; pots=[]; prev=0
    ranks={p:rank_hand(holes[p]+board) for p in range(6) if not folded[p]} if sum(not f for f in folded)>1 else {}
    for level in sorted(set(paid)-{0}):
        contributors=[p for p in range(6) if paid[p]>=level]
        amount=(level-prev)*len(contributors); prev=level
        eligible=[p for p in contributors if not folded[p]]
        if len(contributors)==1: winners=contributors; kind='refund'
        elif not eligible: raise AssertionError('pot has no eligible player')
        elif len(eligible)==1: winners=eligible; kind='pot'
        else:
            best=max(ranks[p] for p in eligible); winners=[p for p in order if p in eligible and ranks[p]==best]; kind='pot'
        for p in winners: payout[p]+=amount//len(winners)
        for p in winners[:amount%len(winners)]: payout[p]+=1
        pots.append({'chips':amount,'winners':winners,'kind':kind})
    assert sum(payout)==sum(paid)
    return payout,pots

def legal_actions(p, stack, street_paid, bet, last_raise, acted, folded, pot):
    """Map legal action IDs to actual additional chips. Deduplicate equal amounts."""
    owe=max(0,bet-street_paid[p]); call=min(stack[p],owe)
    out={1:call}
    if owe: out[0]=0
    others=any(q!=p and not folded[q] and stack[q]>0 for q in range(6))
    reopened=p not in acted or bet-acted[p]>=last_raise
    if not others or not reopened or stack[p]<=owe: return out
    min_add=owe+last_raise
    if stack[p]>=min_add: out[2]=min_add
    for a,frac in enumerate((1/3,1/2,3/4,1),3):
        # Pot raise fraction measured after hypothetical call.
        amount=owe+max(last_raise,math.floor((pot+owe)*frac+0.5))
        if amount<stack[p] and amount not in out.values(): out[a]=amount
    # All-in may be a short raise; it does not reopen action by itself.
    if stack[p] not in out.values(): out[7]=stack[p]
    elif out.get(2)==stack[p]: del out[2];out[7]=stack[p]
    return out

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

class RuleBot:
    def choose(self,x,legal,rng):
        eq=float(x[205]); potodds=float(x[113]); owe=float(x[110]); strong=float(x[192])
        # Fixed heuristic with mild randomization, not an optimal poker player.
        if owe and eq+0.05<potodds and rng.random()<.9:return 0,None
        if eq>.55 or strong>=.5:
            options=[a for a in (5,4,3,2,6,7) if a in legal]
            if options and rng.random()<.65:return options[0],None
        if not owe and rng.random()<.06:
            options=[a for a in (3,2,4) if a in legal]
            if options:return options[0],None
        return 1,None

def play(models,shares,deck_rng,action_rng,samples=8,record=False,trace=False):
    deck=list(range(52));deck_rng.shuffle(deck);order=list(range(6));deck_rng.shuffle(order)
    holes=[deck[2*p:2*p+2] for p in range(6)];full=deck[12:17];folded=[False]*6
    stack=[START]*6;paid=[0]*6;hist=[];paths=[[] for _ in range(6)];events=[];cache={};counts=np.zeros((2,8),int)
    def put(p,n,sp):
        assert 0<=n<=stack[p];stack[p]-=n;paid[p]+=n;sp[p]+=n
    board=[]
    for street,n in enumerate((0,3,4,5)):
        if sum(not f for f in folded)<=1:break
        board=full[:n];sp=[0]*6;acted={};last_raise=BB
        if street==0:put(order[1],SB,sp);put(order[2],BB,sp)
        bet=max(sp);cursor=3 if street==0 else 1
        pending={p for p in range(6) if not folded[p] and stack[p]>0}
        while pending and sum(not f for f in folded)>1:
            can=[q for q in range(6) if not folded[q] and stack[q]>0]
            if len(can)<=1:
                if not can or sp[can[0]]>=bet:break
                pending.intersection_update(can)
            if not pending:break
            while order[cursor%6] not in pending:cursor+=1
            p=order[cursor%6];cursor+=1;pending.remove(p)
            legal=legal_actions(p,stack,sp,bet,last_raise,acted,folded,sum(paid))
            x=observe(p,street,board,holes,folded,stack,paid,sp,bet,last_raise,order,hist,legal,shares[p],samples,cache)
            a,info=models[p].choose(x,legal,action_rng);assert a in legal
            amt=legal[a];counts[p//3,a]+=1
            if record and info is not None:paths[p].append(info)
            oldbet=bet
            if a==0:folded[p]=True
            else:
                put(p,amt,sp)
                if sp[p]>bet:
                    bet=sp[p];inc=bet-oldbet
                    if inc>=last_raise:last_raise=inc
                    pending.update(q for q in range(6) if q!=p and not folded[q] and stack[q]>0 and sp[q]<bet)
            acted[p]=bet;hist.append((p,street,a,amt))
            if trace:events.append({'p':p,'street':street,'action':a,'amount':amt,'board':list(board),'pot':sum(paid),'stack':stack.copy(),'folded':folded.copy(),'legal':legal,'prob':info[4].tolist() if info is not None else None})
            assert sum(stack)+sum(paid)==600
            assert len(hist)<2000
    # In an all-in showdown every remaining board card is dealt; uncontested pot need not reveal future cards.
    show=sum(not f for f in folded)>1
    payout,pots=settle(paid,folded,holes,full if show else board,order[1:]+order[:1]);profit=[stack[p]+payout[p]-START for p in range(6)]
    assert sum(profit)==0 and min(profit)>=-START
    return {'profit':profit,'paths':paths,'counts':counts,'holes':holes,'board':full if show else board,'events':events,'pots':pots,'order':order,'folded':folded}
