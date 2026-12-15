"""Read-only evaluation of recovered official-engine models. Run from repository root."""
import argparse, csv, hashlib, itertools, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.dont_write_bytecode=True
MODES='ABCDEF'; BOTS=('random','tight','station')
STATUS='COMMON_ENGINE_TRAINED_RECOVERY_V1'
ROOT=Path('results/nashpg_common_recovery_v1')
TARGETS=dict(zip(MODES,(1000000,1000000,995520,996800,1000000,1000000)))
PAIRS=list(itertools.combinations(MODES,2))+[(m,b) for m in MODES for b in BOTS]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def atomic_json(p,d):
    from nashpg_recover_v1 import write
    write(p,d)
def write_csv(p,rows):
    from nashpg_recover_v1 import atomic
    def writer(q):
        with q.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic(p,writer)
def setup():
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)

def verify():
    import torch
    from nashpg_common_check import main_train as mt
    engine=mt.verify(); source=mt.hashes(); plan=read(ROOT/'plan.json'); budget=read(ROOT/'budget.json')
    assert plan['engine_hashes']==engine and plan['source_hashes']==source
    assert plan['recovery_sha256']==sha('nashpg_recover_v1.py')
    assert budget['completed'] and budget['actual_training_hands']==6000000 and budget['model_hands']==5992320 and budget['total_training_hands']==6022400
    weights={}; rows=[]
    for m in MODES:
        p=ROOT/m; cfg=read(p/'config.json'); done=read(p/'completed.json'); ledger=read(p/'ledger.json')
        assert cfg['mode']==m and cfg['seed']==42 and cfg['alpha']==.2 and not cfg['smoke']
        assert cfg['engine_hashes']==engine and cfg['source_hashes']==source
        n=TARGETS[m]; lost=1000000-n
        assert done['hands']==ledger['completed_hands']==n and done['updates']*64==n
        assert ledger['status']=='finished' and done['stop_reason']=='hand_limit' and not done['smoke']
        assert done.get('actual_training_hands',n)==1000000 and done.get('lost_hands',0)==lost
        assert sum(done['opponent_counts'].values())==n and done['elapsed_seconds']<=43200
        final=p/'main_final.pt'; d=torch.load(final,map_location='cpu',weights_only=True)
        assert d['hands']==n and d['config']==cfg and not d['smoke']
        model=mt.model_from_checkpoint(d,m)
        assert all(torch.isfinite(x).all().item() for x in model.parameters())
        ck=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True)['trainer']
        assert ck['n']==n and ck['u']*64==n and mt.equal(ck['model'],d['model'])
        if m in 'AB': assert sha(final)==sha(Path('results/nashpg_common_main_v1')/m/'main_final.pt')
        weights[m]=sha(final)
        rows.append(dict(mode=m,model_hands=n,actual_training_hands=1000000,lost_hands=lost,elapsed_seconds=done['elapsed_seconds'],sha256=weights[m]))
        print(m,n,'hands; verified',flush=True)
    return dict(engine_hashes=engine,source_hashes=source,weight_hashes=weights,recovery_sha256=plan['recovery_sha256'],evaluator_sha256=sha(__file__)),rows

def run_match(task):
    import torch
    from nashpg_common_check.model import model_from_checkpoint
    from nashpg_common_check.policy import Policy
    from holdem_common.bots import BOTS as bots
    from holdem_common.match import duplicate_match, Timed
    x,y,deals=task
    def load(m):
        if m not in MODES: return bots[m]()
        d=torch.load(ROOT/m/'main_final.pt',map_location='cpu',weights_only=True)
        return Policy(model_from_checkpoint(d,m).eval().requires_grad_(False))
    a,b=Timed(load(x)),Timed(load(y)); start=time.perf_counter()
    with torch.inference_mode(): res=duplicate_match(a,b,deals,1000)
    bb=float(res['bb100']); half=float(res['ci95']); assert math.isfinite(bb) and math.isfinite(half) and half>=0
    return dict(a=x,b=y,bb100=bb,ci95_low=bb-half,ci95_high=bb+half,deals=deals,hands=2*deals,seed=1000,elapsed_seconds=time.perf_counter()-start,a_act_ms=a.mean_ms() if a.calls>100 else None,b_act_ms=b.mean_ms() if b.calls>100 else None,status=STATUS)
def aggregate(out, rows, deals, smoke):
    write_csv(out/'matches.csv',rows)
    table={m:{} for m in MODES}; bot_scores={m:{} for m in MODES}
    for r in rows:
        x,y=r['a'],r['b']; bb=r['bb100']
        if y in MODES:
            table[x][y]=bb; table[y][x]=-bb
        else: bot_scores[x][y]=bb
    ranks=[]
    for m in MODES:
        if len(table[m])!=5 or len(bot_scores[m])!=3:
            raise RuntimeError('Incomplete evaluation')
        ranks.append(dict(mode=m,internal_mean_bb100=sum(table[m].values())/5,
            bot_mean_bb100=sum(bot_scores[m].values())/3,random=bot_scores[m]['random'],
            tight=bot_scores[m]['tight'],calling=bot_scores[m]['station']))
    ranks.sort(key=lambda r:(-r['internal_mean_bb100'],-r['bot_mean_bb100']))
    for i,r in enumerate(ranks,1): r['rank']=i
    tied=[r['mode'] for r in ranks if (r['internal_mean_bb100'],r['bot_mean_bb100'])==(ranks[0]['internal_mean_bb100'],ranks[0]['bot_mean_bb100'])]
    write_csv(out/'ranking.csv',ranks)
    write_csv(out/'internal_matrix.csv',[dict(mode=m,**{n:table[m].get(n,'') for n in MODES}) for m in MODES])
    result=dict(status=STATUS,smoke=smoke,seed=1000,deals_per_match=deals,evaluation_hands=sum(r['hands'] for r in rows),
                training_updates=0,training_hands=0,representative_candidate=tied[0] if len(tied)==1 and not smoke else None,
                tied_top_candidates=tied if len(tied)>1 else [],ranking=ranks)
    atomic_json(out/'evaluation_summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    for flag in ('check','smoke','run'): g.add_argument('--'+flag,action='store_true')
    p.add_argument('--workers',type=int,choices=(1,2),default=2); a=p.parse_args()
    plan,training=verify(); print('PASS: six final models; 0 training hands',flush=True)
    if a.check: return
    deals=2 if a.smoke else 10000
    out=Path('results/nashpg_common_eval_'+('smoke' if a.smoke else 'full')+'_v1')
    plan.update(seed=1000,deals=deals,smoke=a.smoke,status=STATUS)
    out.mkdir(parents=True,exist_ok=True); pp=out/'plan.json'
    if pp.exists(): assert read(pp)==plan,'Evaluation plan changed'
    else: atomic_json(pp,plan)
    write_csv(out/'training_summary.csv',training)
    rows={}; pending=[]
    for x,y in PAIRS:
        path=out/f'{x}_vs_{y}.json'
        if path.exists():
            r=read(path); assert (r['a'],r['b'],r['deals'],r['seed'],r['hands'],r['status'])==(x,y,deals,1000,2*deals,STATUS)
            assert all(math.isfinite(r[k]) for k in ('bb100','ci95_low','ci95_high'))
            rows[x,y]=r
        else: pending.append((x,y,deals))
    print(f'{len(rows)}/33 existing; {len(pending)} remaining; {66*deals} evaluation hands; no training',flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=setup) as pool:
            futures={pool.submit(run_match,t):t[:2] for t in pending}
            for f in as_completed(futures):
                x,y=futures[f]; r=f.result(); atomic_json(out/f'{x}_vs_{y}.json',r); rows[x,y]=r
                print(f'{len(rows)}/33 {x} vs {y}: {r["bb100"]:+.2f} BB/100',flush=True)
    assert all(sha(ROOT/m/'main_final.pt')==plan['weight_hashes'][m] for m in MODES)
    aggregate(out,[rows[pair] for pair in PAIRS],deals,a.smoke)
if __name__=='__main__': main()
