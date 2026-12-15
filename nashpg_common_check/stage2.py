"""Pre-main validation only. Never launches the official million-hand runs."""
import csv
import hashlib
import json
import random
import time
from collections import OrderedDict, Counter
from pathlib import Path
import torch
import holdem_common as h
from .preflight import verify, git, OUT as PREFLIGHT
from .model import TeamModel, hidden_for_capacity, model_from_checkpoint
from .optimizer import update, frozen
from .policy import Policy

OUT=Path.cwd()/'results'/'nashpg_common_stage2_v1'
BATCH=64
UPDATES=12
RESERVED=6*2*UPDATES*BATCH

def write_json(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(path)

def save(path, data):
    tmp=path.with_suffix('.tmp'); torch.save(data,tmp); tmp.replace(path)

def equal(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

class Bot:
    share=False
    def __init__(self,kind): self.kind=kind
    def act(self,obs,legal,rng):
        choices=[i for i,x in enumerate(legal) if x]
        if self.kind=='calling': return 1
        if self.kind=='random': return rng.choice(choices)
        weights=(.1,.2,.7) if self.kind=='aggressive' else (.5,.45,.05)
        groups=[([i for i in choices if i==0],weights[0]),([i for i in choices if i==1],weights[1]),([i for i in choices if i>=2],weights[2])]
        active=[(g,w) for g,w in groups if g]
        g=rng.choices([g for g,w in active],weights=[w for g,w in active],k=1)[0]
        return rng.choice(g)

def opponent_kind(episode):
    block,offset=divmod(episode,20)
    order=['snapshot']*10+['random']*3+['calling']*3+['heuristic']*4
    random.Random(f'opponent-pool-v1:42:{block}').shuffle(order)
    slots=[i for i,k in enumerate(order) if k=='snapshot']
    random.Random(f'historical-slots-v1:42:{block}').shuffle(slots)
    for i in slots[:5]: order[i]='historical'
    slots=[i for i,k in enumerate(order) if k=='heuristic']
    random.Random(f'blind-slots-v1:42:{block}').shuffle(slots)
    for i,s in enumerate(slots): order[s]='aggressive' if i<2 else 'passive'
    return order[offset]

class Trainer:
    def __init__(self,mode):
        torch.manual_seed(42)
        self.model=TeamModel(mode,hidden_for_capacity(mode,'matched'))
        self.anchor=frozen(self.model); self.opponent=frozen(self.model)
        self.opt=torch.optim.Adam(self.model.parameters(),lr=.0003)
        self.pool=OrderedDict(); self.n=0; self.u=0; self.version=0; self.kinds=Counter()
    def state(self):
        return dict(mode=self.model.mode,hidden=self.model.hidden,model=self.model.state_dict(),anchor=self.anchor.state_dict(),opponent=self.opponent.state_dict(),optimizer=self.opt.state_dict(),pool=[(v,m.state_dict()) for v,m in self.pool.items()],n=self.n,u=self.u,version=self.version,kinds=dict(self.kinds),torch_rng=torch.get_rng_state())
    @classmethod
    def restore(cls,data):
        s=cls(data['mode']); s.model.load_state_dict(data['model'],strict=True); s.anchor.load_state_dict(data['anchor'],strict=True); s.opponent.load_state_dict(data['opponent'],strict=True); s.opt.load_state_dict(data['optimizer'])
        for v,weights in data['pool']:
            m=frozen(s.model); m.load_state_dict(weights,strict=True); s.pool[v]=m
        s.n,s.u,s.version=data['n'],data['u'],data['version']; s.kinds=Counter(data['kinds']); torch.set_rng_state(data['torch_rng']); return s
    def one_update(self):
        samples=[]; pnl=0.; learner=Policy(self.model); mode=self.model.mode
        for k in range(self.n,self.n+BATCH):
            kind=opponent_kind(k) # test only: skip warmup to exercise history in 12 updates
            if kind=='historical' and self.pool:
                version=random.Random(f'historical-model-v1:42:{k}').choice(list(self.pool)); opp=Policy(self.pool[version]); assert version<self.version
            elif kind in ('snapshot','historical'):
                opp=Policy(self.opponent); kind='snapshot'
            else: opp=Bot(kind)
            self.kinds[kind]+=1
            side=k%2; policies=[learner,opp] if side==0 else [opp,learner]
            seed=42000000+k
            hand=h.Hand(h.new_deal(random.Random(seed)),share=tuple(p.share for p in policies))
            rngs=[random.Random(seed*3+1),random.Random(seed*3+2)]; trace=[]
            while not hand.done:
                o=hand.observe(); legal=o['legal']; p=o['player']; t=o['team']
                if t==side:
                    v,a,lp,val=learner.choose(o,legal,rngs[t]); assert v.local_index==(0 if mode in 'CD' else o['member']); assert (o['mate_holes'] is not None)==learner.share
                    if not learner.share: assert not any(v.local[-104:])
                    trace.append((v,a,lp,val,p))
                else: a=opp.act(o,legal,rngs[t])
                assert legal[a]; hand.step(a)
            profit=hand.result()['profit']; assert abs(sum(profit))<1e-8
            team_profit=sum(profit[side*3:side*3+3]); pnl+=team_profit
            for v,a,lp,val,p in trace: samples.append((v,a,lp,val,profit[p]/100 if mode in 'AB' else team_profit/300,1.))
        metrics=update(self.model,self.anchor,self.opt,samples,alpha=.2,seed=42+self.u)
        self.n+=BATCH; self.u+=1
        if self.u%10==0:
            self.pool[self.version]=self.opponent
            while len(self.pool)>8: self.pool.popitem(last=False)
            self.opponent=frozen(self.model); self.anchor=frozen(self.model); self.version=self.u
        for m in [self.anchor,self.opponent,*self.pool.values()]: assert all(not p.requires_grad for p in m.parameters())
        return dict(hands=self.n,update=self.u,bb100=pnl/BATCH*50,**metrics)

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_available()
    hashes=verify(); prior=json.loads((PREFLIGHT/'budget.json').read_text(encoding='utf8'))
    assert prior['completed'] and prior['actual_training_hands']==384 and prior['engine_hashes']==hashes
    OUT.mkdir(parents=True,exist_ok=False)
    budget=dict(stage='pre-main-only',previous_training_hands=384,reserved_training_hands=RESERVED,completed=False,main_hands=0,engine_commit=git('rev-parse','HEAD'),engine_hashes=hashes,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    write_json(OUT/'budget.json',budget)
    rows=[]; start=time.perf_counter()
    for mode in 'ABCDEF':
        t=time.perf_counter(); full=Trainer(mode); expected=[full.one_update() for _ in range(UPDATES)]; final=full.state()
        replay=Trainer(mode); actual=[replay.one_update() for _ in range(10)]
        path=OUT/f'{mode}_checkpoint.pt'; save(path,replay.state()); replay=Trainer.restore(torch.load(path,map_location='cpu',weights_only=True))
        actual.extend(replay.one_update() for _ in range(UPDATES-10))
        assert equal(expected,actual),f'{mode}: metrics differ'; assert equal(final,replay.state()),f'{mode}: state differs'; assert replay.kinds['historical']>0 and list(replay.pool)==[0] and replay.version==10
        row=dict(mode=mode,hands=2*UPDATES*BATCH,updates_each=UPDATES,historical_hands_each=replay.kinds['historical'],seconds=time.perf_counter()-t,reproducible=True,resume_equal=True)
        rows.append(row); write_json(OUT/'report.json',rows); print(row,flush=True)
    assert verify()==hashes
    budget.update(completed=True,actual_training_hands=RESERVED,total_pre_main_hands=384+RESERVED,elapsed_seconds=time.perf_counter()-start); write_json(OUT/'budget.json',budget)
    print(f'PASS: stage2; {RESERVED} training hands; cumulative {384+RESERVED}; NOT main training',flush=True)
if __name__=='__main__': main()
