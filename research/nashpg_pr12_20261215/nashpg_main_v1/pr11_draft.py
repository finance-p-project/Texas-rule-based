"""Provisional research-only single-hand environment and smoke trainer.
NOT the official common engine. No official training or submission supported.
"""
import argparse, csv, json, math, time
from pathlib import Path
from random import Random
import torch
from tournament_env import TournamentHand, duplicate_deck
from tournament_observation import encode
from tournament_models import TeamModel, hidden_for_capacity
from tournament_rewards import hand_rewards
from train_nashpg import update, frozen
from opponent_pool import FixedBot, HistoricalPool, opponent_kind, warmup_kind
from poker_env import hand_rank

class DraftHand(TournamentHand):
    def legal_actions(self):
        if self.done or self.actor is None: return {}
        p=self.actor; own=self.street_bets[p]; stack=self.stacks[p]
        due=self.current_bet-own
        if not 0<=due<=stack: raise RuntimeError('invalid due')
        out={'check':0} if due==0 else {'fold':None,'call':due}
        if len(self._active())>1 and due<stack and not any(self.stacks[q]==0 for q in self._live()):
            paid=sum(self.contributed)+2*due
            out['raise']=(own+min(paid,stack),own+stack)
        return out

    def step(self, action, amount=None):
        if action=='raise':
            p=self.actor; own=self.street_bets[p]
            paid=sum(self.contributed)+2*(self.current_bet-own)
            if amount not in (own+paid,own+self.stacks[p]): raise ValueError('Not a pot raise or all-in')
        return super().step(action,amount)

    def _finish(self):
        live=self._live()
        if len(live)==1: winners=live
        else:
            ranks={p:hand_rank(self._hole[p]+self.board) for p in live}
            best=max(ranks.values()); winners=[p for p in live if ranks[p]==best]
            self.revealed={p:tuple(self._hole[p]) for p in live}
        pot=sum(self.contributed)
        self.payouts=[pot/len(winners) if p in winners else 0 for p in range(6)]
        self.pots=[dict(amount=pot,eligible=tuple(live),winners=tuple(winners),refund=False)]
        self.stacks=[s+x for s,x in zip(self.stacks,self.payouts)]
        self.done=True; self.actor=None
        if not math.isclose(sum(self.stacks),600,abs_tol=1e-8): raise RuntimeError('chip conservation')

class Match:
    def __init__(self,seed,swap=False):
        rng=Random(f'seats:{seed}'); labels=[(t,i) for t in (0,1) for i in range(3)]; rng.shuffle(labels)
        self.teams=tuple(t^int(swap) for t,i in labels); self.player_ids=tuple(i for t,i in labels)
        self.initial=(100,)*6; self.hand=DraftHand(self.initial,1,2,self.teams)
        self.hand.reset(dealer=rng.randrange(6),deck=duplicate_deck(seed,1),deal_mode='duplicate')
    def observation(self):
        o=self.hand.observation()
        if o is not None: o['hand_number']=1
        return o

def play(model,opponent,seed,swap=False,collect=True):
    m=Match(seed,swap); traces=[]; gen=torch.Generator().manual_seed(seed+12345)
    while (obs:=m.observation()) is not None:
        p=obs['player']; own=m.teams[p]==0; policy=model if own else opponent
        o=encode(m,policy.mode); a,lp,v=policy.choose(o,generator=gen)
        if collect and own: traces.append((o,a,lp,v,p))
        m.hand.step(*o.actions[a])
    result=m.hand.result(); rewards=hand_rewards(result,model.mode,m.initial,m.teams)
    return [(o,a,lp,v,rewards[p],1.) for o,a,lp,v,p in traces],result['team_rewards'][0]

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=list('ABCDEF'),default='B'); p.add_argument('--hands',type=int,default=100); p.add_argument('--batch',type=int,default=64); p.add_argument('--alpha',type=float,default=.05); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if not 1<=a.hands<=10000 or not 1<=a.batch<=1024 or not math.isfinite(a.alpha) or a.alpha<0: p.error('draft only: 1..10000 hands')
    torch.set_num_threads(1); torch.manual_seed(42); a.out.mkdir(parents=True,exist_ok=False)
    model=TeamModel(a.mode,hidden_for_capacity(a.mode,'matched')); anchor=frozen(model); opponent=frozen(model); pool=HistoricalPool(8); optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    bots={k:FixedBot(k) for k in ('random','calling','aggressive','passive')}; start=time.perf_counter(); n=u=0; version=0; warm=max(1,a.hands//20)
    config=dict(status='PROVISIONAL_SMOKE_ONLY',seed=42,mode=a.mode,hands=a.hands,alpha=a.alpha,batch=a.batch,torch=str(torch.__version__),central=False,architecture=model.describe(),reward='individual/100 for AB; team/300 for CDEF')
    (a.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    with (a.out/'train.csv').open('w',newline='',encoding='utf8') as f:
        writer=None
        while n<a.hands:
            batch=[]; pnl=0; count=min(a.batch,a.hands-n)
            for k in range(count):
                h=n+k; kind=warmup_kind(42,h,'diverse') if h<warm else opponent_kind(42,h-warm,'historical-blind')
                selected=pool.choose(42,h,version) if kind=='historical' else None
                opp=selected[1] if selected else opponent if kind in ('snapshot','historical') else bots[kind]
                samples,delta=play(model,opp,42000000+h,bool(h%2)); batch.extend(samples); pnl+=delta
            metrics=update(model,anchor,optimizer,batch,alpha=a.alpha,seed=42+u) if batch else {}; n+=count; u+=1
            if u%10==0: pool.add(version,opponent); opponent=frozen(model); version=u; anchor=frozen(model)
            elapsed=time.perf_counter()-start; row=dict(hands=n,update=u,elapsed_seconds=elapsed,hands_per_second=n/elapsed,train_batch_bb100=50*pnl/count,**metrics)
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush(); print(row,flush=True)
    torch.save(dict(mode=a.mode,hidden=model.hidden,model=model.state_dict(),status='PROVISIONAL_SMOKE_ONLY',hands=n),a.out/'draft_final.pt')
if __name__=='__main__': main()
