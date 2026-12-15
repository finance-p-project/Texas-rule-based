"""Local-rule research training. NOT certified as the common engine.
Requires explicit team permission for local-engine main training.
"""
import argparse,csv,json,hashlib,math,os,platform,subprocess,sys,time
from pathlib import Path
import torch
from pr11_draft import play
from tournament_models import TeamModel,hidden_for_capacity,model_from_checkpoint
from train_nashpg import update,frozen
from opponent_pool import FixedBot,HistoricalPool,opponent_kind,warmup_kind
from pilot import save
ROOT=Path(__file__).resolve().parent
MODES='ABCDEF'
PRIOR=833000
ALPHA=.2
BATCH=64
LIMIT=43200
STATUS='LOCAL_ENGINE_NOT_CERTIFIED_FOR_OFFICIAL_SUBMISSION'

def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}

def write_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'); os.replace(tmp,path)

def worker(a):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(42)
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    model=TeamModel(a.mode,hidden_for_capacity(a.mode,'matched')); anchor=frozen(model); opponent=frozen(model)
    pool=HistoricalPool(8); opt=torch.optim.Adam(model.parameters(),lr=.0003)
    bots={k:FixedBot(k) for k in ('random','calling','aggressive','passive')}
    n=u=version=0; start=time.monotonic(); warm=10000; next_save=50000
    cfg=dict(status=STATUS,smoke=a.smoke,mode=a.mode,seed=42,hands=a.hands,alpha=ALPHA,batch=BATCH,threads=1,interop_threads=1,concurrent_runs=2,architecture=model.describe(),reward='individual/100' if a.mode in 'AB' else 'team/300',warmup_hands=warm,lr=.0003,clip=.2,epochs=4,minibatch=256,entropy=.01,value_coef=.5,grad_clip=1.,gamma_effective=1.,anchor_refresh_updates=10,opponent_refresh_updates=10,pool_size=8,opponent_mix='historical-blind',torch=str(torch.__version__),cpu=os.environ.get('PROCESSOR_IDENTIFIER',platform.processor()),logical_cpus=os.cpu_count(),physical_cores=a.cores,ram_gb=a.ram,source_hashes=hashes())
    write_json(out/'config.json',cfg)
    def checkpoint():
        save(dict(mode=a.mode,hidden=model.hidden,model=model.state_dict(),optimizer=opt.state_dict(),anchor=anchor.state_dict(),opponent=opponent.state_dict(),pool=[(v,m.state_dict()) for v,m in pool.models.items()],version=version,hands=n,update=u,elapsed_seconds=time.monotonic()-start,torch_rng=torch.get_rng_state(),config=cfg),out/'checkpoint.pt')
    with (out/'train.csv').open('x',newline='',encoding='utf8') as f:
        writer=None
        while n<a.hands and time.monotonic()-start<LIMIT:
            batch=[]; pnl=0.; count=0
            for h in range(n,min(n+BATCH,a.hands)):
                if time.monotonic()-start>=LIMIT: break
                kind=warmup_kind(42,h,'diverse') if h<warm else opponent_kind(42,h-warm,'historical-blind')
                selected=pool.choose(42,h,version) if kind=='historical' else None
                opp=selected[1] if selected else opponent if kind in ('snapshot','historical') else bots[kind]
                samples,delta=play(model,opp,42000000+h,bool(h%2)); batch.extend(samples); pnl+=delta; count+=1
            if not count: break
            # Do not start an optimizer step once time limit has been reached.
            # Finish an already started update; the small final update/save can overshoot wall time.
            if time.monotonic()-start>=LIMIT:
                n+=count; break
            metrics=update(model,anchor,opt,batch,alpha=ALPHA,seed=42+u); n+=count; u+=1
            if u%10==0: pool.add(version,opponent); opponent=frozen(model); version=u; anchor=frozen(model)
            elapsed=time.monotonic()-start; row=dict(hands=n,update=u,elapsed_seconds=elapsed,hands_per_second=n/elapsed,train_batch_bb100=50*pnl/count,**metrics)
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush()
            if n>=next_save: checkpoint(); next_save+=50000
            if u%100==0 or n==a.hands: print(row,flush=True)
    checkpoint(); save(dict(mode=a.mode,hidden=model.hidden,model=model.state_dict(),hands=n,status=STATUS,config=cfg),out/'main_final.pt')
    # Strict round-trip load; no further updates.
    restored=model_from_checkpoint(torch.load(out/'main_final.pt',map_location='cpu',weights_only=True),a.mode)
    if not all(torch.equal(x,y) for x,y in zip(model.parameters(),restored.parameters())): raise RuntimeError('Reload mismatch')
    result=dict(mode=a.mode,hands=n,updates=u,elapsed_seconds=time.monotonic()-start,stop_reason='hand_limit' if n==a.hands else 'time_limit',status=STATUS)
    write_json(out/'completed.json',result); print(result,flush=True)

def launch(a):
    if not a.smoke and not a.confirm_local_training: raise SystemExit('Before main runs: obtain team approval for training on the local engine. Then use --confirm-local-training.')
    if not a.smoke and a.hands!=1000000: raise SystemExit('Main plan must use 1,000,000 hands per type (time cap may stop earlier).')
    if a.smoke and a.hands>1000: raise SystemExit('Smoke maximum is 1000 hands/type.')
    prior=PRIOR+a.extra_prior
    if prior+6*a.hands>7000000: raise SystemExit('Budget exceeded')
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/'plan.json',dict(status=STATUS,smoke=a.smoke,prior_hands=prior,reserved_main_hands=6*a.hands,total_upper_bound=prior+6*a.hands,alpha=ALPHA,seed=42,source_hashes=hashes()))
    for pair in ('AB','CD','EF'):
        procs=[]
        for mode in pair:
            log=(a.out/(mode+'.log')).open('x',encoding='utf8')
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--mode',mode,'--hands',str(a.hands),'--out',str(a.out/mode),'--cores',str(a.cores),'--ram',str(a.ram)]
            if a.smoke: cmd.append('--smoke')
            else: cmd.append('--confirm-local-training')
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT); procs.append((proc,log,mode)); print('Started',mode,flush=True)
        failures=[]
        for proc,log,mode in procs:
            code=proc.wait(); log.close(); print(mode,'exit',code,flush=True)
            if code: failures.append(mode)
        if failures: raise SystemExit('Failed: '+', '.join(failures)+'; preserve results; do not restart automatically.')
    rows=[json.loads((a.out/m/'completed.json').read_text()) for m in MODES]
    with (a.out/'summary.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_json(a.out/'budget.json',dict(prior_hands=prior,actual_main_hands=sum(r['hands'] for r in rows),total_hands=prior+sum(r['hands'] for r in rows),evaluation_hands=0,status=STATUS))
    print('All training runs completed; official engine evaluation still required.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--hands',type=int,default=1000000); p.add_argument('--mode',choices=list(MODES)); p.add_argument('--worker',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--confirm-local-training',action='store_true'); p.add_argument('--extra-prior',type=int,default=0); p.add_argument('--cores',type=int,default=4); p.add_argument('--ram',type=float,default=7.9); a=p.parse_args()
    if not 1<=a.hands<=1000000 or a.extra_prior<0: p.error('Invalid hands or budget')
    if a.worker:
        if not a.mode or (not a.smoke and (not a.confirm_local_training or a.hands!=1000000)): p.error('Invalid worker settings')
        worker(a)
    else: launch(a)
