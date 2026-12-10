"""Independent per-type PPO + frozen-snapshot self-play; CPU and Windows friendly."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, copy, csv, itertools, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from engine import play, RuleBot, MODES, DIM, BB, NAMES
VERSION='v4.0'; TYPES=list(MODES); PAIRS=list(itertools.combinations(TYPES,2))
torch.set_num_threads(1)

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf-8');os.replace(tmp,path)

def atomic_torch(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.fc1=nn.Linear(DIM,128);self.fc2=nn.Linear(128,64);self.actor=nn.Linear(64,8);self.critic=nn.Linear(64,1)
        for l in (self.fc1,self.fc2,self.actor,self.critic):nn.init.orthogonal_(l.weight,gain=.01 if l is self.actor else 1. if l is self.critic else 2**.5);nn.init.zeros_(l.bias)
    def forward(self,x):
        h=torch.tanh(self.fc2(torch.tanh(self.fc1(x))));return self.actor(h),self.critic(h).squeeze(-1)

class Policy:
    def __init__(self,net):self.net=net;self.sync()
    def sync(self):self.params=[(l.weight.detach().numpy().copy(),l.bias.detach().numpy().copy()) for l in (self.net.fc1,self.net.fc2,self.net.actor,self.net.critic)]
    def choose(self,x,legal,rng):
        (w,b),(w2,b2),(wa,ba),(wv,bv)=self.params;h=np.tanh(w2@np.tanh(w@x+b)+b2);logits=wa@h+ba;mask=np.zeros(8,bool);mask[list(legal)]=True
        z=logits[mask].astype(np.float64);prob=np.exp(z-z.max());prob/=prob.sum();ids=np.flatnonzero(mask);a=int(rng.choices(ids.tolist(),weights=prob.tolist(),k=1)[0]);pr=np.zeros(8,np.float32);pr[mask]=prob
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

def config(args):return {'version':VERSION,'warmup':args.warmup,'selfplay':args.selfplay,'snapshot':args.snapshot,'checkpoint':args.checkpoint,'rollout':args.rollout,'equity_samples':args.equity_samples,'eval':args.eval,'dim':DIM,'hidden':[128,64],'actions':list(NAMES)}

def train_type(seed,mode,args,root):
    cfg=config(args);d=root/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True);ck=d/f'{mode}_checkpoint.pt';done=d/f'{mode}_model.pt';log=d/f'{mode}_progress.json';total=args.warmup+args.selfplay
    if done.exists():
        data=torch.load(done,map_location='cpu',weights_only=False)
        if data['config']!=cfg:raise ValueError(f'Config mismatch: {done}; use another --out')
        print(f'[{seed} {mode}] completed, skip',flush=True);return load_models(data['weights'])
    s=seed*100+1;torch.manual_seed(s);dr=random.Random(seed*1000+11);ar=random.Random(seed*1000+22);models=make(mode);opp=None;traces=[];step=0;interval=[0,0];recent=[];counts=np.zeros(8,int);losses=[];fixed=[RuleBot()]*3;share=MODES[mode][1];central=MODES[mode][0]
    if ck.exists():
        c=torch.load(ck,map_location='cpu',weights_only=False)
        if c['config']!=cfg:raise ValueError(f'Config mismatch: {ck}; use another --out')
        for p,w,o in zip(models,c['weights'],c['optimizers']):p.net.load_state_dict(w);p.opt.load_state_dict(o);p.sync()
        opp=load_models(c['opponent']) if c['opponent'] else None;step=c['step'];traces=c['traces'];dr.setstate(c['deck_rng']);ar.setstate(c['action_rng']);torch.set_rng_state(c['torch_rng']);print(f'[{seed} {mode}] resume {step}',flush=True)
    # checkpoints always at rollout boundary, no pending experiences.
    while step<total:
        in_self=step>=args.warmup
        if in_self and (opp is None or (step-args.warmup)%args.snapshot==0):opp=clone(models)
        boundaries=[total,((step//args.rollout)+1)*args.rollout,((step//args.checkpoint)+1)*args.checkpoint]
        if in_self:boundaries.append(args.warmup+((step-args.warmup)//args.snapshot+1)*args.snapshot)
        else:boundaries.append(args.warmup)
        end=min(boundaries);start=time.monotonic()
        for _ in range(step,end):
            result=play(seats(models)+(seats(opp) if in_self else fixed),[share]*3+[share if in_self else False]*3,dr,ar,args.equity_samples,record=True)
            profits=result['profit'];team=sum(profits[:3]);shared=team/(3*BB)
            for p,model in enumerate(seats(models)):model.collect(result['paths'][p],shared if central else profits[p]/BB)
            interval[0]+=team;interval[1]+=1;counts+=result['counts'][0]
        for p in models:
            l=p.update()
            if l is not None:losses.append(l)
        step=end
        save=step==total or step==args.warmup or step%args.checkpoint==0
        if save:
            metrics=np.mean(losses,axis=0).tolist() if losses else [0.,0.,0.];traces.append({'hands':step,'phase':'self-play' if in_self else 'fixed','bb100':100*interval[0]/(BB*max(1,interval[1])),'actions':(counts/max(1,counts.sum())).tolist(),'actor_loss':metrics[0],'critic_loss':metrics[1],'entropy':metrics[2]});interval=[0,0];counts[:]=0;losses=[]
            atomic_torch(ck,{'config':cfg,'step':step,'weights':state(models),'optimizers':[p.opt.state_dict() for p in models],'opponent':state(opp) if opp else None,'traces':traces,'deck_rng':dr.getstate(),'action_rng':ar.getstate(),'torch_rng':torch.get_rng_state()})
            print(f'[{seed} {mode}] {step:,}/{total:,} {traces[-1]["phase"]} BB/100={traces[-1]["bb100"]:.2f}',flush=True)
        atomic_json(log,{'seed':seed,'mode':mode,'hands':step,'total':total,'phase':'self-play' if in_self else 'fixed','traces':traces,'complete':step==total})
    atomic_torch(done,{'config':cfg,'seed':seed,'mode':mode,'weights':state(models),'traces':traces});return clone(models)

def evaluate(a,b,modea,modeb,seed,n,samples):
    vals=[];counts=np.zeros((2,8),np.int64);wins=0;ties=0
    for orientation in (0,1):
        dr=random.Random(seed);ar=random.Random(seed+104729+orientation);sh=[MODES[modea][1]]*3+[MODES[modeb][1] if modeb in MODES else False]*3
        for _ in range(n):
            models=seats(a)+seats(b);r=play(models if not orientation else models[3:]+models[:3],sh if not orientation else sh[3:]+sh[:3],dr,ar,samples)
            v=sum(r['profit'][:3])*(-1 if orientation else 1);vals.append(v/BB);counts+=r['counts'] if not orientation else r['counts'][::-1];wins+=v>0;ties+=v==0
    return {'a':modea,'b':modeb,'hands':len(vals),'bb100':float(np.mean(vals)*100),'hand_win_rate':wins/len(vals),'tie_rate':ties/len(vals),'action_rates':(counts/np.maximum(1,counts.sum(axis=1,keepdims=True))).tolist()}

def run_seed(seed,args):
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True);d=root/f'seed_{seed}';models={m:train_type(seed,m,args,root) for m in TYPES};out=d/'evaluation.json'
    if out.exists():
        data=json.loads(out.read_text(encoding='utf-8'))
        if data['config']==config(args):return data
        raise ValueError('evaluation config mismatch')
    pairs=[];baseline=[]
    for i,(a,b) in enumerate(PAIRS):
        r=evaluate(models[a],models[b],a,b,seed*100000+i,args.eval,args.equity_samples);pairs.append(r);print(f'[{seed}] {a} vs {b}: {r["bb100"]:+.2f} BB/100',flush=True)
    for i,a in enumerate(TYPES):baseline.append(evaluate(models[a],[RuleBot()]*3,a,'fixed',seed*100000+100,args.eval,args.equity_samples))
    data={'seed':seed,'config':config(args),'pairs':pairs,'baseline':baseline};atomic_json(out,data);return data

def summarize(root):
    rows=[]
    for p in sorted(Path(root).glob('seed_*/evaluation.json')):
        d=json.loads(p.read_text(encoding='utf-8'))
        for r in d['pairs']+d['baseline']:rows.append({'seed':d['seed'],'a':r['a'],'b':r['b'],'hands':r['hands'],'bb100':r['bb100'],'hand_win_rate':r['hand_win_rate']})
    if rows:
        p=Path(root)/'summary.csv';tmp=p.with_suffix('.tmp');
        with tmp.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        os.replace(tmp,p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--warmup',type=int,default=10000);ap.add_argument('--selfplay',type=int,default=90000);ap.add_argument('--seeds',nargs='+',type=int,default=list(range(42,52)));ap.add_argument('--snapshot',type=int,default=1000);ap.add_argument('--checkpoint',type=int,default=5000);ap.add_argument('--rollout',type=int,default=128);ap.add_argument('--equity-samples',type=int,default=8);ap.add_argument('--eval',type=int,default=5000,help='hands per orientation');ap.add_argument('--workers',type=int,default=1);ap.add_argument('--out',default='ppo_results');args=ap.parse_args()
    if min(args.warmup,args.selfplay,args.snapshot,args.checkpoint,args.rollout,args.eval,args.equity_samples,args.workers)<1:ap.error('positive values required')
    if len(set(args.seeds))!=len(args.seeds):ap.error('duplicate seed')
    print('V4 PPO | 4 isolated training types | fixed then same-type snapshot self-play',flush=True)
    if args.workers==1:
        for seed in args.seeds:run_seed(seed,args);summarize(args.out)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(run_seed,s,args) for s in args.seeds]):f.result();summarize(args.out)
    print('Training and evaluation complete.',flush=True)
if __name__=='__main__':main()
