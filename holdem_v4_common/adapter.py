"""Bridge unmodified PR12 engine observations to the original V4 feature encoder."""
import numpy as np
from holdem_common.engine import new_deal,play_hand,BB
from .features import MODES,encode_observation

def legacy_last_raise(obs):
    """V4 retains max raise increment per street; common engine stores latest."""
    sp=[0]*6; bet=0; last=BB
    if obs['street']==0:
        sp[obs['order'][1]]=1;sp[obs['order'][2]]=2;bet=BB
    for p,st,a,amount in obs['history']:
        if st==obs['street'] and a!=0:
            sp[p]+=amount
            if sp[p]>bet:
                last=max(last,sp[p]-bet);bet=sp[p]
    return last

def adapt(obs, legal):
    p=obs['player']; holes=[None]*6;holes[p]=list(obs['hole'])
    mates=obs['mate_holes']
    if mates is not None:
        for q,h in mates.items():
            if q==p or q//3!=p//3:raise ValueError('Invalid teammate cards')
            holes[q]=list(h)
    return dict(player=p,player_id=obs['member'],team=obs['team'],street=obs['street'],board=list(obs['board']),
                holes=holes,folded=list(obs['folded']),stack=list(obs['stack']),paid=list(obs['total_bet']),
                street_paid=list(obs['street_bet']),bet=obs['bet'],last_raise=legacy_last_raise(obs),
                order=list(obs['order']),history=list(obs['history']),share=mates is not None,
                legal={i:None for i,ok in enumerate(legal) if ok})

class Team:
    """One object per team, using the exact PR12 act(obs, legal, rng) interface."""
    def __init__(self, models, share, samples=8, record=False):
        if len(models) not in (1,3): raise ValueError('Expected 1 or 3 models')
        self.models=models;self.share=bool(share);self.samples=samples;self.record=record
        self.counts=np.zeros(4,dtype=np.int64);self.begin_hand()
    def begin_hand(self):
        self.cache={};self.paths=[[],[],[]]
    def act(self, obs, legal, rng):
        if (obs['mate_holes'] is not None)!=self.share:raise ValueError('Unexpected sharing')
        raw=adapt(obs,legal)
        x=encode_observation(raw,self.samples,self.cache)
        idx=obs['member'];model=self.models[0 if len(self.models)==1 else idx]
        if not self.record and hasattr(model,'act_only'):
            a,info=model.act_only(x,raw['legal'],rng),None
        else:
            a,info=model.choose(x,raw['legal'],rng)
        if not legal[a]:raise ValueError('Illegal policy action')
        self.counts[a]+=1
        if self.record and info is not None:self.paths[idx].append(info)
        return a

def play(models,shares,deck_rng,action_rng,samples=8,record=False):
    # Training: retain V4 team seating/RNG/trajectory design; only PR12 progresses the hand.
    a=Team(models[:3],shares[0],samples,record)
    b=Team(models[3:],shares[3],samples,False)
    r=play_hand((a,b),new_deal(deck_rng),(action_rng,action_rng))
    return dict(profit=r['profit'],paths=a.paths+b.paths,counts=np.stack([a.counts,b.counts]))
