"""Independent per-type PPO + frozen-snapshot self-play; CPU and Windows friendly."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, copy, csv, itertools, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .features import RuleBot, MODES, DIM, BB, NAMES
from .adapter import play, Team
from holdem_common.bots import BOTS
from holdem_common import engine as common_engine
from holdem_common.match import duplicate_match, Timed
import platform, hashlib, math
VERSION='v4-ppo-common.1'
REVISION=VERSION
ENGINE_COMMIT='5bd68f7836511b18dda26f8630dfd72d0eb4bb0f'
RULES_COMMIT='0ab7caf603ea3d8476f0dc5c2937850fb1b92891'
TIME_LIMIT=12*3600
FINALIZE_RESERVE=60
from .selection import select_representative
TYPES=list(MODES); PAIRS=list(itertools.combinations(TYPES,2))
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def replace_with_retry(tmp,path):
    for i in range(20):
        try:
            os.replace(tmp,path);return
        except PermissionError:
            if i==19: raise
            time.sleep(.1*(i+1))

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf-8');replace_with_retry(tmp,path)

def atomic_torch(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);replace_with_retry(tmp,path)

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.fc1=nn.Linear(DIM,128);self.fc2=nn.Linear(128,64);self.actor=nn.Linear(64,4);self.critic=nn.Linear(64,1)
        for l in (self.fc1,self.fc2,self.actor,self.critic):nn.init.orthogonal_(l.weight,gain=.01 if l is self.actor else 1. if l is self.critic else 2**.5);nn.init.zeros_(l.bias)
    def forward(self,x):
        h=torch.tanh(self.fc2(torch.tanh(self.fc1(x))));return self.actor(h),self.critic(h).squeeze(-1)

class Policy:
    def __init__(self,net):self.net=net;self.sync()
    def sync(self):self.params=[(l.weight.detach().numpy().copy(),l.bias.detach().numpy().copy()) for l in (self.net.fc1,self.net.fc2,self.net.actor,self.net.critic)]
    def act_only(self,x,legal,rng):
        (w,b),(w2,b2),(wa,ba),_=self.params
        h=np.tanh(w2@np.tanh(w@x+b)+b2)
        logits=wa@h+ba;mask=np.zeros(4,bool);mask[list(legal)]=True
        z=logits[mask].astype(np.float64);prob=np.exp(z-z.max());prob/=prob.sum()
        return int(rng.choices(np.flatnonzero(mask).tolist(),weights=prob.tolist(),k=1)[0])
    def choose(self,x,legal,rng):
        (w,b),(w2,b2),(wa,ba),(wv,bv)=self.params;h=np.tanh(w2@np.tanh(w@x+b)+b2);logits=wa@h+ba;mask=np.zeros(4,bool);mask[list(legal)]=True
        z=logits[mask].astype(np.float64);prob=np.exp(z-z.max());prob/=prob.sum();ids=np.flatnonzero(mask);a=int(rng.choices(ids.tolist(),weights=prob.tolist(),k=1)[0]);pr=np.zeros(4,np.float32);pr[mask]=prob
        return a,(x,mask,a,float(np.log(max(float(pr[a]),1e-30))),pr,float((wv@h+bv)[0]))

class PPO(Policy):
    def __init__(self):super().__init__(Net());self.opt=torch.optim.Adam(self.net.parameters(),lr=.0003);self.buffer=[]
    def collect(self,path,reward):
        # GAE on each player's own sequence, terminal reward, gamma=1. Shared networks pool these sequences.
        nextval=0.;gae=0.
        for i in range(len(path)-1,-1,-1):
            x,m,a,logp,pr,v=path[i];r=reward if i==len(path)-1 else 0.;delta=r+nextval-v;gae=delta+.95*gae;self.buffer.append((x,m,a,logp,gae,gae+v));nextval=v
    def update(self):
        if not self.buffer:return None
        x,m,a,old,adv,ret=zip(*self.buffer);self.buffer.clear();x=torch.tensor(np.stack(x));m=torch.tensor(np.stack(m));a=torch.tensor(a);old=torch.tensor(old,dtype=torch.float32);adv=torch.tensor(adv,dtype=torch.float32);ret=torch.tensor(ret,dtype=torch.float32);adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8);logs=[]
        for _ in range(4):
            for idx in torch.randperm(len(x)).split(256):
                logits,v=self.net(x[idx]);dist=torch.distributions.Categorical(logits=logits.masked_fill(~m[idx],-1e9));lp=dist.log_prob(a[idx]);ratio=torch.exp(lp-old[idx]);p=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean();vl=(v-ret[idx]).square().mean();ent=dist.entropy().mean();loss=p+.5*vl-.01*ent
                self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),.5);self.opt.step();logs.append([float(p.detach()),float(vl.detach()),float(ent.detach())])
        self.sync();return np.mean(logs,axis=0).tolist()

def make(mode):return [PPO() for _ in range(1 if MODES[mode][0] else 3)]
def seats(models):return models*3 if len(models)==1 else models
def clone(models):return [Policy(copy.deepcopy(p.net)) for p in models]
def state(models):return [p.net.state_dict() for p in models]
def load_models(weights):
    result=[]
    for w in weights:
        n=Net();n.load_state_dict(w);result.append(Policy(n))
    return result

def config(args):
    return dict(version=VERSION, engine_sha256=hashlib.sha256(Path(common_engine.__file__).read_bytes()).hexdigest(),
                engine_commit=ENGINE_COMMIT,engine_version='1.0.0', seed=42, warmup=args.warmup, selfplay=args.selfplay,
                snapshot=args.snapshot, checkpoint=args.checkpoint, rollout=args.rollout,
                equity_samples=args.equity_samples, dim=DIM, hidden=[128,64], actions=list(NAMES),
                reward_individual='profit/BB', reward_team='sum(profit[:3])/(3*BB)',
                central_coordinator=False, lr=.0003, clip=.2, gamma=1., gae_lambda=.95,
                entropy=.01, value_coef=.5, epochs=4, minibatch=256, grad_clip=.5)

def device_info(workers):
    try:
        import psutil
        memory=psutil.virtual_memory().total
        cores=psutil.cpu_count(logical=False)
    except ImportError:
        memory=None;cores=None
    return dict(cpu=platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER') or platform.machine(),
                logical_cores=os.cpu_count(), physical_cores=cores, memory_bytes=memory,
                threads_per_run=1, simultaneous_runs=workers, platform=platform.platform(), torch=str(torch.__version__))

def train_type(mode,args):
    seed=42;cfg=config(args);d=Path(args.out)/'seed_42';d.mkdir(parents=True,exist_ok=True)
    ck,done,log=(d/f'{mode}_{suffix}' for suffix in ('checkpoint.pt','model.pt','progress.json'))
    total=args.warmup+args.selfplay
    if done.exists():
        data=torch.load(done,map_location='cpu',weights_only=True)
        if data['config']!=cfg: raise ValueError(f'Config mismatch: {done}')
        print(f'[42 {mode}] completed, skip',flush=True);return
    torch.manual_seed(seed*100+1);dr=random.Random(seed*1000+11);ar=random.Random(seed*1000+22)
    models=make(mode);opp=None;traces=[];step=0;elapsed=0.;share=MODES[mode][1];team_reward=MODES[mode][2]
    interval_hands=0;interval_profit=0.;counts=np.zeros(4,int);losses=[]
    fixed=[RuleBot()]*3
    hardware=device_info(args.workers)
    if ck.exists():
        c=torch.load(ck,map_location='cpu',weights_only=True)
        if c['config']!=cfg: raise ValueError(f'Config mismatch: {ck}')
        for p,w,o in zip(models,c['weights'],c['optimizers']):
            p.net.load_state_dict(w);p.opt.load_state_dict(o);p.sync()
        opp=load_models(c['opponent']) if c['opponent'] else None
        step=c['step'];traces=c['traces'];elapsed=c['elapsed_seconds'];hardware=c['hardware']
        dr.setstate(c['deck_rng']);ar.setstate(c['action_rng']);torch.set_rng_state(c['torch_rng'])
        print(f'[42 {mode}] resume {step:,}',flush=True)
    journal=d/f'{mode}_attempts.json'
    if journal.exists():
        prior=json.loads(journal.read_text(encoding='utf-8'))
        if prior['config']!=cfg: raise ValueError(f'Config mismatch: {journal}')
        attempted_upper=max(step,prior['attempted_upper'])
        elapsed=max(elapsed,prior['elapsed_seconds'])
        legacy_history=prior.get('legacy_history',False)
    else:
        attempted_upper=step
        legacy_history=step>0
    started=time.monotonic()
    def record_attempts():
        atomic_json(journal,dict(config=cfg,revision=REVISION,mode=mode,
                                 attempted_upper=attempted_upper,elapsed_seconds=runtime(),
                                 legacy_history=legacy_history,processed_hands=step))
    def runtime(): return elapsed+time.monotonic()-started
    def save_checkpoint():
        nonlocal interval_hands,interval_profit,counts,losses
        if interval_hands:
            metrics=np.mean(losses,axis=0).tolist() if losses else [0.,0.,0.]
            traces.append(dict(hands=step,phase='self-play' if step>args.warmup else 'fixed',
                               bb100=100*interval_profit/(BB*interval_hands),
                               actions=(counts/max(1,counts.sum())).tolist(),actor_loss=metrics[0],
                               critic_loss=metrics[1],entropy=metrics[2],elapsed_seconds=runtime()))
            interval_hands=0;interval_profit=0.;counts[:]=0;losses=[]
        atomic_torch(ck,dict(config=cfg,step=step,weights=state(models),optimizers=[p.opt.state_dict() for p in models],
                            opponent=state(opp) if opp else None,traces=traces,deck_rng=dr.getstate(),
                            action_rng=ar.getstate(),torch_rng=torch.get_rng_state(),elapsed_seconds=runtime(),hardware=hardware))
        atomic_json(log,dict(seed=42,mode=mode,hands=step,total=total,phase='self-play' if step>=args.warmup else 'fixed',
                             traces=traces,complete=False,elapsed_seconds=runtime(),hardware=hardware))
        print(f'[42 {mode}] {step:,}/{total:,} | {runtime()/3600:.2f}h | BB/100={traces[-1]["bb100"] if traces else 0:.2f}',flush=True)
    while step<total and runtime()<TIME_LIMIT-FINALIZE_RESERVE:
        in_self=step>=args.warmup
        if in_self and (opp is None or (step-args.warmup)%args.snapshot==0): opp=clone(models)
        boundaries=[total,((step//args.rollout)+1)*args.rollout,((step//args.checkpoint)+1)*args.checkpoint]
        boundaries.append(args.warmup+((step-args.warmup)//args.snapshot+1)*args.snapshot if in_self else args.warmup)
        end=min(boundaries)
        # Reserve the upcoming rollout BEFORE calling the engine. Interrupted
        # rollouts remain conservatively counted rather than silently disappearing.
        reserved=end-step
        start_step=step
        attempted_upper+=reserved
        record_attempts()
        for _ in range(step,end):
            if runtime()>=TIME_LIMIT-FINALIZE_RESERVE: break
            r=play(seats(models)+(seats(opp) if in_self else fixed),
                   [share]*3+[share if in_self else False]*3,dr,ar,args.equity_samples,record=True)
            profits=r['profit'];team=sum(profits[:3])
            for p,model in enumerate(seats(models)):
                model.collect(r['paths'][p],team/(3*BB) if team_reward else profits[p]/BB)
            interval_hands+=1;interval_profit+=team;counts+=r['counts'][0];step+=1
        attempted_upper-=reserved-(step-start_step)
        record_attempts()
        for model in models:
            loss=model.update()
            if loss is not None: losses.append(loss)
        if step==total or step==args.warmup or step%args.checkpoint==0 or runtime()>=TIME_LIMIT-FINALIZE_RESERVE: save_checkpoint()
    reason='target' if step==total else 'time_limit_reserve'
    if interval_hands or not ck.exists(): save_checkpoint()
    data=dict(config=cfg,seed=42,mode=mode,weights=state(models),traces=traces,hands=step,
              total=total,stop_reason=reason,elapsed_seconds=runtime(),hardware=hardware,revision=REVISION,rules_commit=RULES_COMMIT)
    data['attempted_hands_upper_bound']=attempted_upper
    data['legacy_history']=legacy_history
    data['time_limit_seconds']=TIME_LIMIT
    atomic_torch(done,data)
    record_attempts()
    atomic_json(log,dict(seed=42,mode=mode,hands=step,total=total,complete=True,stop_reason=reason,
                         traces=traces,elapsed_seconds=runtime(),hardware=hardware,attempted_hands_upper_bound=attempted_upper,legacy_history=legacy_history,revision=REVISION))
    print(f'[42 {mode}] saved: {reason} ({step:,} hands)',flush=True)

def evaluate_task(spec,args):
    a,b=spec
    d=Path(args.out)/'seed_42'
    def get(name):
        if name in BOTS:return BOTS[name]()
        saved=torch.load(d/f'{name}_model.pt',map_location='cpu',weights_only=True)
        if saved['config']!=config(args):raise ValueError('Evaluation config mismatch')
        return Team(load_models(saved['weights']),MODES[name][1],args.equity_samples)
    pa,pb=get(a),get(b);ta,tb=Timed(pa),Timed(pb)
    r=duplicate_match(ta,tb,args.eval,1000)
    v=r['bb100'];half=r['ci95']
    def rates(t):
        c=getattr(t.policy,'counts',None)
        return None if c is None else (c/max(1,c.sum())).tolist()
    return dict(a=a,b=b,hands=2*args.eval,bb100=v,ci95_low=v-half,ci95_high=v+half,
                uncertain=v-half<=0<=v+half,action_rates=[rates(ta),rates(tb)],
                act_ms={a:ta.mean_ms() if ta.calls>100 else None,b:tb.mean_ms() if tb.calls>100 else None},
                timed_decisions={a:max(0,ta.calls-100),b:max(0,tb.calls-100)})

def validate(args):
    d=Path(args.out)/'seed_42'
    hashes={}
    for m in TYPES:
        path=d/f'{m}_model.pt'
        if not path.exists(): raise FileNotFoundError(f'Missing model: {path}')
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['config']!=config(args):raise ValueError('Not a compatible common-engine model')
        hashes[m]=hashlib.sha256(path.read_bytes()).hexdigest()
    specs=PAIRS+[(m,b) for m in TYPES for b in BOTS]
    cache=d/'evaluation_matches.json'
    key=dict(engine_commit=ENGINE_COMMIT,model_hashes=hashes,seed=1000,deals=args.eval)
    rows={}
    if cache.exists():
        saved=json.loads(cache.read_text(encoding='utf-8'))
        if saved['key']==key:rows=saved['rows']
    todo=[s for s in specs if '|'.join(s) not in rows]
    def save(r):
        rows[r['a']+'|'+r['b']]=r
        atomic_json(cache,dict(key=key,rows=rows))
        print(f"{r['a']} vs {r['b']}: {r['bb100']:+.2f} +/- {(r['ci95_high']-r['ci95_low'])/2:.2f}",flush=True)
    if args.eval_workers==1:
        for spec in todo:save(evaluate_task(spec,args))
    elif todo:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=min(args.eval_workers,len(todo))) as pool:
            for f in as_completed([pool.submit(evaluate_task,spec,args) for spec in todo]):save(f.result())
    pairs=[rows['|'.join(spec)] for spec in specs]
    scores={}
    for m in TYPES:
        internal=[r['bb100'] if r['a']==m else -r['bb100'] for r in pairs if r['b'] in TYPES and m in (r['a'],r['b'])]
        bots=[r['bb100'] for r in pairs if r['a']==m and r['b'] in BOTS]
        scores[m]=dict(internal_bb100=float(np.mean(internal)),bot_bb100=float(np.mean(bots)))
    chosen,tied=select_representative(scores)
    atomic_json(d/'evaluation.json',dict(engine_commit=ENGINE_COMMIT,validation_seed=1000,deals_per_match=args.eval,
                  evaluation_hands=sum(r['hands'] for r in pairs),pairs=pairs,scores=scores,
                  selection_rule='maximum internal BB/100; exact mean tie uses maximum bot BB/100',
                  exact_ties=tied,selected=chosen,revision=REVISION,rules_commit=RULES_COMMIT,
                  timing_note='Per-match act ms during evaluation; use benchmark.py separately on common equipment, single thread, no parallel load.'))
    with (d/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['a','b','hands','bb100','ci95_low','ci95_high','uncertain']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(pairs)
    print(f'Common-engine representative: {chosen}',flush=True)

def write_run_summary(args):
    d=Path(args.out)/'seed_42'; rows={}
    for mode in TYPES:
        progress=d/f'{mode}_progress.json';attempts=d/f'{mode}_attempts.json'
        if not progress.exists() and not attempts.exists(): continue
        p=json.loads(progress.read_text(encoding='utf-8')) if progress.exists() else {}
        a=json.loads(attempts.read_text(encoding='utf-8')) if attempts.exists() else {}
        rows[mode]=dict(saved_hands=p.get('hands',0),attempted_hands_upper_bound=a.get('attempted_upper',p.get('hands',0)),
                        elapsed_seconds=max(p.get('elapsed_seconds',0),a.get('elapsed_seconds',0)),
                        complete=p.get('complete',False),stop_reason=p.get('stop_reason'),
                        legacy_history=a.get('legacy_history',not bool(a)))
    atomic_json(d/'training_budget.json',dict(engine_commit=ENGINE_COMMIT,revision=REVISION,rules_commit=RULES_COMMIT,
                   total_saved_hands=sum(r['saved_hands'] for r in rows.values()),
                   total_attempted_upper_in_this_output=sum(r['attempted_hands_upper_bound'] for r in rows.values()),
                   official_budget=7000000,modes=rows,
                   note='Counts only this output directory; record other official-engine experiments separately.'))

def main():
    ap=argparse.ArgumentParser(description='V4 PPO on pinned PR12 common engine')
    ap.add_argument('--types',nargs='+',choices=TYPES,default=TYPES)
    ap.add_argument('--warmup',type=int,default=10000);ap.add_argument('--selfplay',type=int,default=990000)
    ap.add_argument('--snapshot',type=int,default=1000);ap.add_argument('--checkpoint',type=int,default=5000)
    ap.add_argument('--rollout',type=int,default=128);ap.add_argument('--equity-samples',type=int,default=8)
    ap.add_argument('--eval',type=int,default=10000);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--out',default='pr12_common_results');ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--eval-workers',type=int,default=1)
    ap.add_argument('--eval-only',action='store_true')
    args=ap.parse_args()
    if min(args.warmup,args.selfplay,args.snapshot,args.checkpoint,args.rollout,args.equity_samples,args.eval,args.workers,args.eval_workers)<1: ap.error('positive values required')
    if args.eval<2 or args.warmup+args.selfplay>1000000 or len(set(args.types))!=len(args.types): ap.error('invalid hand count or duplicate types')
    args.workers=min(args.workers,len(args.types))
    if not args.eval_only:
        if args.workers==1:
            for m in args.types: train_type(m,args)
        else:
            from concurrent.futures import ProcessPoolExecutor,as_completed
            with ProcessPoolExecutor(max_workers=min(args.workers,len(args.types))) as pool:
                for future in as_completed([pool.submit(train_type,m,args) for m in args.types]): future.result()
    write_run_summary(args)
    if args.evaluate or args.eval_only: validate(args)
if __name__=='__main__':main()
