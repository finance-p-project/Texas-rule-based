"""Common engine training. Run --smoke first; official training is explicit."""
import argparse, csv, hashlib, json, os, platform, random, subprocess, sys, time
from pathlib import Path
from collections import Counter
import torch
import holdem_common as h
from .preflight import verify, git
from .stage2 import Trainer, Bot, opponent_kind, save, write_json, equal
from .optimizer import update, frozen
from .policy import Policy
from .model import model_from_checkpoint

ROOT=Path.cwd().resolve()
SMOKE=ROOT/'results'/'nashpg_common_main_smoke_v1'
MAIN=ROOT/'results'/'nashpg_common_main_v1'
STAGE3=ROOT/'results'/'nashpg_common_stage3_v1'
MODES='ABCDEF'
BATCH=64
MAIN_HANDS=1_000_000
MAIN_WARMUP=10_000
SMOKE_HANDS=1280
SMOKE_WARMUP=640
LIMIT=43200
MARGIN=30
PRIOR=14720
SMOKE_COST=6*SMOKE_HANDS

def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}

def warmup_kind(k):
    block,offset=divmod(k,10)
    order=['random']*4+['calling']*2+['aggressive']*2+['passive']*2
    random.Random(f'warmup-pool-v1:42:{block}').shuffle(order)
    return order[offset]

def scheduled_kind(k,warm):
    return warmup_kind(k) if k<warm else opponent_kind(k-warm)

def batch_count(n,target):
    if not 0<=n<=target: raise ValueError('Invalid hand count')
    return min(BATCH,target-n)

def may_start(now,deadline):
    return now < deadline-MARGIN

class MainTrainer(Trainer):
    def one_batch(self,target,warm,deadline):
        samples=[]; pnl=0.; learner=Policy(self.model); mode=self.model.mode
        count=0; kinds=Counter()
        for k in range(self.n,self.n+batch_count(self.n,target)):
            if not may_start(time.monotonic(),deadline): break
            kind=scheduled_kind(k,warm)
            if kind=='historical' and self.pool:
                version=random.Random(f'historical-model-v1:42:{k}').choice(list(self.pool))
                assert version<self.version
                opp=Policy(self.pool[version])
            elif kind in ('snapshot','historical'):
                opp=Policy(self.opponent); kind='snapshot'
            else: opp=Bot(kind)
            kinds[kind]+=1
            side=k%2; policies=[learner,opp] if side==0 else [opp,learner]
            seed=42000000+k
            hand=h.Hand(h.new_deal(random.Random(seed)),share=tuple(p.share for p in policies))
            rngs=[random.Random(seed*3+1),random.Random(seed*3+2)]; trace=[]
            while not hand.done:
                o=hand.observe(); legal=o['legal']; p=o['player']; t=o['team']
                if t==side:
                    v,a,lp,val=learner.choose(o,legal,rngs[t])
                    assert v.local_index==(0 if mode in 'CD' else o['member'])
                    assert (o['mate_holes'] is not None)==learner.share
                    if not learner.share: assert not any(v.local[-104:])
                    trace.append((v,a,lp,val,p))
                else: a=opp.act(o,legal,rngs[t])
                assert legal[a]; hand.step(a)
            profit=hand.result()['profit']; assert abs(sum(profit))<1e-8
            team_profit=sum(profit[side*3:side*3+3]); pnl+=team_profit
            for v,a,lp,val,p in trace:
                samples.append((v,a,lp,val,profit[p]/100 if mode in 'AB' else team_profit/300,1.))
            count+=1
        self.n+=count; self.kinds.update(kinds)
        if not count or not may_start(time.monotonic(),deadline):
            return dict(hands=self.n,update=self.u,discarded_hands=count),False
        metrics=update(self.model,self.anchor,self.opt,samples,alpha=.2,seed=42+self.u)
        self.u+=1
        if self.u%10==0:
            self.pool[self.version]=self.opponent
            while len(self.pool)>8: self.pool.popitem(last=False)
            self.opponent=frozen(self.model); self.anchor=frozen(self.model); self.version=self.u
        for m in [self.anchor,self.opponent,*self.pool.values()]: assert all(not p.requires_grad for p in m.parameters())
        return dict(hands=self.n,update=self.u,bb100=pnl/count*50,**metrics),True

def read(p): return json.loads(p.read_text(encoding='utf8'))

def config(mode,smoke,engine,source):
    return dict(mode=mode,smoke=smoke,target=SMOKE_HANDS if smoke else MAIN_HANDS,
                warmup=SMOKE_WARMUP if smoke else MAIN_WARMUP,seed=42,alpha=.2,batch=BATCH,
                lr=.0003,epochs=4,minibatch=256,clip=.2,entropy=.01,value_coef=.5,grad_clip=1.,gamma_effective=1.,
                reward='individual/100' if mode in 'AB' else 'team/300',pool_size=8,refresh_updates=10,
                warmup_mix=dict(random=.4,calling=.2,aggressive=.2,passive=.2),
                main_mix=dict(snapshot=.25,historical=.25,random=.15,calling=.15,aggressive=.1,passive=.1),
                torch=str(torch.__version__),threads=1,concurrent_runs=2,device='cpu',time_limit_seconds=LIMIT,
                shutdown_margin_seconds=MARGIN,engine_version=h.VERSION,engine_commit=git('rev-parse','HEAD'),
                engine_hashes=engine,source_hashes=source,cpu=os.environ.get('PROCESSOR_IDENTIFIER',platform.processor()),
                physical_cores=4,logical_cpus=os.cpu_count(),ram_gib=8274980/1048576)

def worker(mode,smoke,resume=False):
    start=time.monotonic()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    engine=verify(); source=hashes(); root=SMOKE if smoke else MAIN
    plan=read(root/'plan.json'); assert plan['engine_hashes']==engine and plan['source_hashes']==source and plan['smoke']==smoke
    out=root/mode; cfg=config(mode,smoke,engine,source); target=cfg['target']; warm=cfg['warmup']
    if resume:
        assert not smoke and not (out/'completed.json').exists()
        stored_cfg=read(out/'config.json'); assert {k:v for k,v in stored_cfg.items() if k!='architecture'}==cfg
        cfg=stored_cfg
        ledger=read(out/'ledger.json'); assert ledger['status']=='paused', 'Only a clean pause is resumable; preserve interrupted runs.'
        saved=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
        trainer=MainTrainer.restore(saved['trainer']); assert trainer.n==ledger['completed_hands']
        elapsed=float(saved['elapsed_seconds']); assert elapsed==ledger['elapsed_seconds']
        assert not (out/'STOP').exists(), 'Remove STOP before resuming'
    else:
        out.mkdir(exist_ok=False); trainer=MainTrainer(mode); elapsed=0.
        cfg['architecture']=trainer.model.describe(); write_json(out/'config.json',cfg)
    # Architecture metadata is not part of the static configuration comparison.
    deadline=start+LIMIT-elapsed
    def spent(): return elapsed+time.monotonic()-start
    def checkpoint(status):
        duration=spent()
        save(out/'checkpoint.pt',dict(trainer=trainer.state(),elapsed_seconds=duration))
        write_json(out/'ledger.json',dict(status=status,completed_hands=trainer.n,reserved_upper=trainer.n,elapsed_seconds=duration))
    checkpoint('running')
    with (out/'train.csv').open('a' if resume else 'x',newline='',encoding='utf8') as f:
        writer=None
        while trainer.n<target and may_start(time.monotonic(),deadline):
            if (out/'STOP').exists():
                checkpoint('paused'); print(mode,'PAUSED',trainer.n,flush=True); return 75
            write_json(out/'ledger.json',dict(status='in_flight',completed_hands=trainer.n,reserved_upper=trainer.n+batch_count(trainer.n,target),elapsed_seconds=spent()))
            row,updated=trainer.one_batch(target,warm,deadline)
            if updated:
                row.update(elapsed_seconds=spent(),hands_per_second=trainer.n/max(spent(),1e-9))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row));
                    if f.tell()==0: writer.writeheader()
                writer.writerow(row); f.flush()
            write_json(out/'ledger.json',dict(status='running',completed_hands=trainer.n,reserved_upper=trainer.n,elapsed_seconds=spent()))
            if trainer.u%100==0 or trainer.n==target:
                checkpoint('running'); print(mode,row,flush=True)
            if not updated: break
    checkpoint('finished')
    final=dict(mode=mode,hidden=trainer.model.hidden,model=trainer.model.state_dict(),hands=trainer.n,config=cfg,smoke=smoke)
    save(out/'main_final.pt',final)
    restored=model_from_checkpoint(torch.load(out/'main_final.pt',map_location='cpu',weights_only=True),mode)
    assert equal(restored.state_dict(),trainer.model.state_dict())
    assert verify()==engine and hashes()==source
    reason='hand_limit' if trainer.n==target else 'time_limit'
    assert trainer.n<=target and spent()<=LIMIT, 'Training exceeded declared time limit; preserve evidence'
    if smoke:
        assert trainer.n==target and trainer.kinds['historical']>0 and trainer.u==target//BATCH
    result=dict(mode=mode,hands=trainer.n,updates=trainer.u,elapsed_seconds=spent(),stop_reason=reason,opponent_counts=dict(trainer.kinds),smoke=smoke)
    write_json(out/'completed.json',result); print(result,flush=True); return 0

def launch(smoke,resume=False):
    engine=verify(); source=hashes(); root=SMOKE if smoke else MAIN
    prior=read(STAGE3/'budget.json'); assert prior['completed'] and prior['total_pre_main_hands']==PRIOR and prior['engine_hashes']==engine
    if not smoke:
        test=read(SMOKE/'budget.json'); assert test['completed'] and test['actual_training_hands']==SMOKE_COST and test['engine_hashes']==engine and test['source_hashes']==source
    reserved=SMOKE_COST if smoke else 6*MAIN_HANDS
    prior_count=PRIOR if smoke else PRIOR+SMOKE_COST
    assert prior_count+(reserved if smoke else 0)<=1_000_000 and prior_count+reserved<=7_000_000
    plan=dict(smoke=smoke,previous_training_hands=prior_count,reserved_training_hands=reserved,engine_hashes=engine,source_hashes=source,completed=False,seed=42)
    if resume:
        assert not smoke and read(root/'plan.json')==plan
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(root/'plan.json',plan)
    for pair in ('AB','CD','EF'):
        jobs=[]
        try:
            for m in pair:
                out=root/m
                if resume and (out/'completed.json').exists(): continue
                continuing=resume and out.exists()
                if continuing:
                    assert read(out/'ledger.json')['status']=='paused' and not (out/'STOP').exists()
                log=(root/(m+'.log')).open('a' if resume else 'x',encoding='utf8')
                cmd=[sys.executable,'-u','-m','nashpg_common_check.main_train','--worker',m,'--smoke' if smoke else '--main']
                if continuing: cmd.append('--resume')
                p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT); jobs.append((m,p,log)); print('Started',m,flush=True)
            # Stop starting subsequent pairs if any worker fails or pauses.
            codes={}
            for m,p,log in jobs:
                codes[m]=p.wait(); print(m,'exit',codes[m],flush=True)
            if any(codes.values()): raise SystemExit('Pair stopped; inspect logs and ledgers. No automatic restart.')
        finally:
            for m,p,log in jobs:
                if p.poll() is None: p.terminate(); p.wait()
                log.close()
    rows=[read(root/m/'completed.json') for m in MODES]
    actual=sum(r['hands'] for r in rows)
    assert actual<=reserved
    if smoke: assert actual==reserved
    write_json(root/'budget.json',dict(plan,completed=True,actual_training_hands=actual,total_training_hands=prior_count+actual,rows=rows))
    print(f'PASS: {"main smoke" if smoke else "main training"}; {actual} training hands; cumulative {prior_count+actual}',flush=True)

def self_test():
    assert batch_count(999_999,MAIN_HANDS)==1 and batch_count(MAIN_HANDS,MAIN_HANDS)==0
    assert batch_count(0,MAIN_HANDS)==64
    assert may_start(69.9,100) and not may_start(70,100)
    assert Counter(warmup_kind(k) for k in range(10000))==dict(random=4000,calling=2000,aggressive=2000,passive=2000)
    assert Counter(scheduled_kind(k,10000) for k in range(10000,10200))==dict(snapshot=50,historical=50,random=30,calling=30,aggressive=20,passive=20)
    assert PRIOR+SMOKE_COST==22400 and PRIOR+SMOKE_COST+6*MAIN_HANDS==6022400
    print('PASS: scheduling, hand caps, deadline guard and budget arithmetic; 0 training hands')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--smoke',action='store_true'); g.add_argument('--main',action='store_true'); g.add_argument('--self-test',action='store_true')
    p.add_argument('--worker',choices=list(MODES)); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.resume and not a.main: p.error('Only main supports clean pause/resume')
    if a.worker: raise SystemExit(worker(a.worker,a.smoke,a.resume))
    launch(a.smoke,a.resume)
if __name__=='__main__': main()
