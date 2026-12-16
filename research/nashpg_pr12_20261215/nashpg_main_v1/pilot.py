"""Provisional B-only KL exploration. Not official training or official validation."""
import argparse,csv,json,math,time,os,sys,subprocess,hashlib
from pathlib import Path
import torch
from pr11_draft import play
from tournament_models import TeamModel,hidden_for_capacity
from train_nashpg import update,frozen
from opponent_pool import FixedBot,HistoricalPool,opponent_kind,warmup_kind

ALPHAS=(0.,.05,.1,.2)
ROOT=Path(__file__).resolve().parent

def save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def worker(a):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(42)
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    model=TeamModel('B',hidden_for_capacity('B','matched')); anchor=frozen(model); opponent=frozen(model)
    pool=HistoricalPool(8); opt=torch.optim.Adam(model.parameters(),lr=.0003)
    bots={k:FixedBot(k) for k in ('random','calling','aggressive','passive')}
    n=u=version=0; start=time.monotonic(); warm=max(1,a.hands//20); next_save=50000
    cfg=dict(status='PROVISIONAL_PILOT_NOT_FOR_SUBMISSION',mode='B',seed=42,hands=a.hands,alpha=a.alpha,batch=64,threads=1,concurrent_runs=2,architecture=model.describe(),reward='individual/100',warmup_hands=warm,torch=str(torch.__version__),cpu=os.environ.get('PROCESSOR_IDENTIFIER','unknown'),source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')})
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    def checkpoint():
        save(dict(mode='B',hidden=model.hidden,model=model.state_dict(),optimizer=opt.state_dict(),anchor=anchor.state_dict(),opponent=opponent.state_dict(),pool=[(v,m.state_dict()) for v,m in pool.models.items()],version=version,hands=n,update=u,elapsed_seconds=time.monotonic()-start,torch_rng=torch.get_rng_state(),config=cfg),out/'checkpoint.pt')
    with (out/'train.csv').open('w',newline='',encoding='utf8') as f:
        writer=None
        while n<a.hands and time.monotonic()-start<43200:
            batch=[]; pnl=0; count=0
            for h in range(n,min(n+64,a.hands)):
                if time.monotonic()-start>=43200: break
                kind=warmup_kind(42,h,'diverse') if h<warm else opponent_kind(42,h-warm,'historical-blind')
                selected=pool.choose(42,h,version) if kind=='historical' else None
                opp=selected[1] if selected else opponent if kind in ('snapshot','historical') else bots[kind]
                samples,delta=play(model,opp,42000000+h,bool(h%2)); batch.extend(samples); pnl+=delta; count+=1
            if not count: break
            metrics=update(model,anchor,opt,batch,alpha=a.alpha,seed=42+u); n+=count; u+=1
            if u%10==0: pool.add(version,opponent); opponent=frozen(model); version=u; anchor=frozen(model)
            elapsed=time.monotonic()-start; row=dict(hands=n,update=u,elapsed_seconds=elapsed,hands_per_second=n/elapsed,train_batch_bb100=50*pnl/count,**metrics)
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush()
            if n>=next_save: checkpoint(); next_save+=50000
            if u%100==0 or n==a.hands: print(row,flush=True)
    checkpoint(); save(dict(mode='B',hidden=model.hidden,model=model.state_dict(),hands=n,status=cfg['status']),out/'pilot_final.pt')
    # Fixed local controls, not official common bots. Paired deals, no updates.
    results={}
    for kind in ('random','calling','heuristic'):
        bot=FixedBot(kind); vals=[]
        for i in range(a.deals):
            seed=1000000000+i
            vals.append(sum(play(model,bot,seed,swap,False)[1] for swap in (False,True))/2*50)
        mean=sum(vals)/len(vals); se=math.sqrt(sum((x-mean)**2 for x in vals)/max(1,len(vals)-1)/len(vals)); results[kind]=dict(bb100=mean,ci95=[mean-1.96*se,mean+1.96*se],hands=2*a.deals)
    (out/'pilot_eval.json').write_text(json.dumps(dict(status=cfg['status'],trained_hands=n,alpha=a.alpha,validation_seed=1000,results=results),indent=2),encoding='utf8'); print(results,flush=True)

def launch(a):
    if a.hands*4+33000>1000000: raise SystemExit('Exploration budget exceeded')
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'plan.json').write_text(json.dumps(dict(prior_smoke_hands=33000,reserved_pilot_hands=a.hands*4,main_hands=0,official=False),indent=2))
    for pair in (ALPHAS[:2],ALPHAS[2:]):
        procs=[]
        for alpha in pair:
            name=f'alpha_{alpha:g}'; log=(a.out/(name+'.log')).open('w',encoding='utf8')
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--alpha',str(alpha),'--hands',str(a.hands),'--deals',str(a.deals),'--out',str(a.out/name)]
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT); procs.append((proc,log,name)); print('Started',name,flush=True)
        failures=[]
        for proc,log,name in procs:
            code=proc.wait(); log.close(); print(name,'exit',code,flush=True)
            if code: failures.append(name)
        if failures: raise SystemExit('Failed: '+', '.join(failures))
    rows=[]
    for alpha in ALPHAS:
        r=json.loads((a.out/f'alpha_{alpha:g}'/'pilot_eval.json').read_text()); scores=[v['bb100'] for v in r['results'].values()]; rows.append(dict(alpha=alpha,hands=r['trained_hands'],random=scores[0],calling=scores[1],heuristic=scores[2],mean=sum(scores)/3))
    with (a.out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('Pilot only; compare results before freezing settings.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--hands',type=int,default=200000); p.add_argument('--deals',type=int,default=1000); p.add_argument('--worker',action='store_true'); p.add_argument('--alpha',type=float,choices=ALPHAS,default=.05); a=p.parse_args()
    if not 1<=a.hands<=200000 or not 1<=a.deals<=10000: p.error('Invalid pilot size')
    (worker if a.worker else launch)(a)
