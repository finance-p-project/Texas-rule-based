"""Offline fixed-limit Hold'em experiment. NumPy only; no real money.
Four treatments: individual, team, central, central_private.
Central means a single team controller reused for all three turns, not a joint simultaneous action.
"""
import argparse, csv, json, random, os
# Small matrix operations are faster with one BLAS thread.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
from collections import Counter
import numpy as np
from holdem_marl import play_hand, summarize, BB, START, NAMES

MODES = ('individual','team','central','central_private')
DIM = 259  # 52 own, 52 board, 4 street, 5 table, 6*7 public seats, 2*52 teammate cards

def encode(pid, street, board, holes, active, street_paid, paid, bet, raises, order, last, legal, private=False):
    x = np.zeros(DIM, dtype=np.float32)
    x[holes[pid]]=1
    x[np.asarray(board,dtype=int)+52]=1
    x[104+street]=1
    position=order.index(pid)
    x[108:113]=[sum(paid)/(6*START),bet/START,(bet-street_paid[pid])/START,raises/3,position/5]
    relative=order[position:]+order[:position]
    teammates=[]
    for j,other in enumerate(relative):
        k=113+j*7
        same=(other<3)==(pid<3)
        x[k:k+4]=[other in active,same,street_paid[other]/START,paid[other]/START]
        if last[other] is not None: x[k+4+last[other]]=1
        if same and other!=pid: teammates.append(other)
    if private:
        for j,other in enumerate(teammates):
            # All teammate cards, including folded teammates, in this artificial offline condition.
            x[155+j*52+np.asarray(holes[other])]=1
    mask=np.zeros(3,dtype=bool); mask[legal]=True
    return x,mask

class RandomPolicy:
    def action(self,state,legal,epsilon,rng): return rng.choice(legal)


def adam_ascent(params, grads, first, second, step, lr):
    """Apply the original V3 gradient clipping and Adam ascent update."""
    norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
    scale = min(1, 5 / max(norm, 1e-8))
    for i, (weight, gradient) in enumerate(zip(params, grads)):
        gradient = gradient * scale
        first[i] = .9 * first[i] + .1 * gradient
        second[i] = .999 * second[i] + .001 * gradient * gradient
        weight += lr * (first[i] / (1 - .9**step)) / (
            np.sqrt(second[i] / (1 - .999**step)) + 1e-8
        )


class Policy:
    def __init__(self,rng,hidden):
        self.params=[rng.normal(0,1/np.sqrt(DIM),(DIM,hidden)).astype(np.float32),np.zeros(hidden,np.float32),np.zeros((hidden,3),np.float32),np.zeros(3,np.float32)]
        self.m=[np.zeros_like(p) for p in self.params]; self.v=[np.zeros_like(p) for p in self.params]; self.t=0; self.baseline=0.; self.samples=[]
    def forward(self,x,mask):
        w1,b1,w2,b2=self.params
        h=np.tanh(x@w1+b1); z=np.where(mask,h@w2+b2,-np.inf); p=np.exp(z-z.max(axis=-1,keepdims=True)); p/=p.sum(axis=-1,keepdims=True)
        return h,p
    def action(self,state,legal,epsilon,rng):
        _,p=self.forward(*state)
        return rng.choices(legal,weights=p[legal],k=1)[0]
    def record(self,history,reward): self.samples.extend((x,a,reward) for x,a in history)
    def learn(self,hands,lr):
        if not self.samples:return
        states,actions,rewards=zip(*self.samples); x=np.stack([s[0] for s in states]); masks=np.stack([s[1] for s in states]); r=np.asarray(rewards,np.float32)
        h,p=self.forward(x,masks); dz=-p.copy();dz[np.arange(len(actions)),actions]+=1
        dz*=(r-self.baseline)[:,None]/hands
        dh=(dz@self.params[2].T)*(1-h*h)
        grads=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
        self.t+=1
        adam_ascent(self.params,grads,self.m,self.v,self.t,lr)
        self.baseline=.95*self.baseline+.05*float(r.mean());self.samples.clear()
    def export(self):return {k:v.tolist() for k,v in zip(('w1','b1','w2','b2'),self.params)}

def make_team(mode,seed,hidden):
    rng=np.random.default_rng(seed);return [Policy(rng,hidden) for _ in range(1 if mode.startswith('central') else 3)]

def seats(team):return team*3 if len(team)==1 else team

def run_hand(left,right,dr,ar,mode_a,mode_b,callback=None):
    def obs(pid,street,board,holes,active,street_paid,paid,bet,raises,order,last,legal):
        return encode(pid,street,board,holes,active,street_paid,paid,bet,raises,order,last,legal,(mode_a if pid<3 else mode_b)=='central_private')
    return play_hand(seats(left)+seats(right),dr,ar,0,'public',encode_observation=obs,on_result=callback)

def train(mode,seed,hands,hidden,batch,lr,*,make_policies=make_team):
    team=make_policies(mode,seed,hidden);opponents=[RandomPolicy() for _ in range(3)]
    dr=random.Random(seed);ar=random.Random(seed+100);trace=[];total=0.;segment=0.
    def result(history,profit):
        shared=sum(profit[:3])/(3*BB)
        for p,model in enumerate(seats(team)):
            model.record(history[p],profit[p]/BB if mode=='individual' else shared)
    for hand in range(1,hands+1):
        b,_,_=run_hand(team,opponents,dr,ar,mode,'random',result);total-=b;segment-=b
        if hand%batch==0 or hand==hands:
            for model in team:model.learn((hand-1)%batch+1,lr)
        if hand%1000==0 or hand==hands:
            trace.append({'hand':hand,'cumulative_chips':total,'recent_chips':segment});segment=0.
        if hand%10000==0 or hand==hands:
            print(f'Seed {seed} | {mode} | {hand:,}/{hands:,} hands',flush=True)
    return team,trace

def evaluate(left,right,mode_a,mode_b,n,seed):
    dr=random.Random(seed);ar=random.Random(seed+1);values=[];counts=[Counter(),Counter()]
    for _ in range(n):
        b,acts,_=run_hand(left,right,dr,ar,mode_a,mode_b);values.append(b)
        for i in range(2):counts[i].update(acts[i])
    out=summarize(values)
    for i,tag in enumerate('AB'):
        for a,name in enumerate(NAMES):out[f'{tag}_{name}_rate']=counts[i][a]/sum(counts[i].values())
    return out

def experiment(seed,args,*,train_team=train,metadata=None):
    teams={};traces={};baseline=[];randoms=[RandomPolicy() for _ in range(3)];eval_seed=seed+1000000
    for mode in MODES:
        team,trace=train_team(mode,seed,args.train,args.hidden,args.batch_size,args.lr);teams[mode]=team;traces[mode]=trace
        baseline.append({'mode':mode,**evaluate(team,randoms,mode,'random',args.eval,eval_seed)})
        print(seed,mode,'trained',args.train,flush=True)
    results=[]
    for i,a in enumerate(MODES):
        for b in MODES[i+1:]:
            ab=evaluate(teams[a],teams[b],a,b,args.eval,eval_seed)
            ba=evaluate(teams[b],teams[a],b,a,args.eval,eval_seed)
            results.append({'a':a,'b':b,'seed':seed,'eval_per_orientation':args.eval,'A_bb_per_100':(ab['A_bb_per_100']+ba['B_bb_per_100'])/2,'B_bb_per_100':(ab['B_bb_per_100']+ba['A_bb_per_100'])/2,'forward':ab,'reverse':ba})
    data={'version':2,'seed':seed,'training_hands_per_team':args.train,'eval_per_orientation':args.eval,'hidden':args.hidden,'dim':DIM,'batch_size':args.batch_size,'learning_rate':args.lr,'teams':{m:[p.export() for p in t] for m,t in teams.items()},'traces':traces,'baseline':baseline,'results':results}
    if metadata:
        data.update(metadata)
    target=args.out/f'policy_{seed}.json'; temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False),encoding='utf8');temp.replace(target)
    return data

def main(*,train_team=train,metadata=None):
    metadata = metadata or {}
    algorithm = metadata.get('algorithm', 'reinforce')
    baseline_out = Path(__file__).resolve().parent / 'reinforce_results'
    default_out = baseline_out.parent / f'{algorithm}_results'
    p=argparse.ArgumentParser(description="Four-type multi-seed Holdem training. Defaults: 4 million hands.")
    p.add_argument('--train',type=int,default=100000)
    p.add_argument('--eval',type=int,default=5000)
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(42,52)))
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--out',type=Path,default=default_out)
    p.add_argument('--rebuild-app',action='store_true',help='Rebuild the REINFORCE offline app after each completed seed (default output only)')
    p.add_argument('--overwrite',action='store_true',help='Retrain instead of skipping matching completed seeds')
    args=p.parse_args()
    if min(args.train,args.hidden,args.batch_size)<1 or args.hidden>256 or args.eval<2 or not np.isfinite(args.lr) or args.lr<=0 or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds):p.error('invalid training settings')
    if algorithm != 'reinforce' and args.out.resolve() == baseline_out:
        p.error('use a separate output folder for this algorithm')
    if args.rebuild_app and (algorithm != 'reinforce' or args.out.resolve() != baseline_out):
        p.error('--rebuild-app requires REINFORCE and its default output folder')
    args.out.mkdir(parents=True,exist_ok=True)
    config={'version':2,'training_hands_per_team':args.train,'eval_per_orientation':args.eval,'hidden':args.hidden,'dim':DIM,'batch_size':args.batch_size,'learning_rate':args.lr,**metadata}
    def write_summary():
        rows=[]
        for path in sorted(args.out.glob('policy_*.json')):
            d=json.loads(path.read_text(encoding='utf8'))
            if d.get('algorithm', 'reinforce') != algorithm or not all(d.get(k)==v for k,v in config.items()):continue
            algorithm_column = {'algorithm': algorithm} if metadata else {}
            rows.extend({**algorithm_column,'training_hands_per_team':d['training_hands_per_team'],**{k:v for k,v in r.items() if k not in ('forward','reverse')}} for r in d['results'])
        if rows:
            target=args.out/'summary.csv';tmp=target.with_suffix('.tmp')
            with tmp.open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            tmp.replace(target)
    for i,seed in enumerate(args.seeds,1):
        path=args.out/f'policy_{seed}.json'
        if path.exists() and not args.overwrite:
            d=json.loads(path.read_text(encoding='utf8'))
            if d.get('algorithm', 'reinforce') != algorithm or not all(d.get(k)==v for k,v in config.items()) or d.get('seed')!=seed or set(d.get('teams',{}))!=set(MODES) or len(d.get('results',[]))!=6:
                raise SystemExit(f'{path} uses different settings or is incomplete. Use another --out folder or --overwrite.')
            print(f'[{i}/{len(args.seeds)}] Seed {seed} already complete; skipping.',flush=True)
        else:
            print(f'[{i}/{len(args.seeds)}] Training seed {seed}',flush=True)
            experiment(seed,args,train_team=train_team,metadata=metadata)
        write_summary()
        if args.rebuild_app:
            from build_app import build
            build()
    print('Complete:',args.out,flush=True)
if __name__=='__main__':main()
