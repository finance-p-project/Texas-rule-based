"""Read-only validation of A-F policies with PR #12 common engine.
Run from Texas-holdem, using the existing .venv. No training.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
PIN = '5bd68f7836511b18dda26f8630dfd72d0eb4bb0f'
MODES = 'ABCDEF'
BOTS = ('random', 'tight', 'station')
STATUS = 'COMMON_ENGINE_PR12_EVAL_LOCAL_TRAINING_NOT_CERTIFIED'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def check_engine(repo):
    if git(repo, 'rev-parse', 'HEAD') != PIN:
        raise RuntimeError('Wrong engine commit: checkout ' + PIN)
    if git(repo, 'status', '--porcelain', '--untracked-files=no', '--', 'holdem_common'):
        raise RuntimeError('Tracked common engine files are modified')
    # Verify the imported files are the exact Git blobs at the pinned revision.
    paths = git(repo, 'ls-tree', '-r', '--name-only', PIN, 'holdem_common').splitlines()
    hashes = {}
    for name in paths:
        p = repo / name
        actual = git(repo, 'hash-object', str(p))
        expected = git(repo, 'rev-parse', PIN + ':' + name)
        if actual != expected:
            raise RuntimeError('Engine file mismatch: ' + name)
        hashes[name] = sha(p)
    return hashes


def card(n):
    if type(n) is not int or not 0 <= n < 52:
        raise ValueError('Invalid common card')
    return '23456789TJQKA'[n // 4] + 'cdhs'[n % 4]


def adapt(obs, legal, mode):
    """Reconstruct the training encoder input from permitted common observations only."""
    from tournament_observation import encode
    p = obs['player']
    if obs['team'] != p // 3 or obs['member'] != p % 3:
        raise RuntimeError('Unexpected team/member ordering')
    if len(legal) != 4 or not legal[1]:
        raise RuntimeError('Unexpected legal mask')
    due = obs['to_call']
    own = obs['street_bet'][p]
    stack = obs['stack'][p]
    actions = {'call': due, 'fold': None} if due else {'check': 0}
    if legal[3]:
        # DraftHand exposed raise-to bounds, not chips paid.
        actions['raise'] = (own + min(obs['pot'] + 2 * due, stack), own + stack)
    history = []
    # Original encoder uses counts of fold, check, call and raise, not sizes.
    for q, street, action, paid in obs['history']:
        name = ('fold', 'check' if paid == 0 else 'call', 'raise', 'raise')[action]
        history.append((street, q, name, paid))
    holes = [() for _ in range(6)]
    holes[p] = tuple(map(card, obs['hole']))
    mates = obs['mate_holes']
    if mode in 'BDE':
        if mates is None or set(mates) != set(obs['teammates']):
            raise RuntimeError('Missing allowed teammate cards')
        for q, h in mates.items():
            if q // 3 != p // 3:
                raise RuntimeError('Unexpected opponent cards')
            holes[q] = tuple(map(card, h))
    elif mates is not None:
        raise RuntimeError('Unexpected teammate cards for non-sharing type')
    local = dict(player=p, teams=(0,0,0,1,1,1), street=('preflop','flop','turn','river')[obs['street']],
        board=tuple(map(card,obs['board'])), stacks=tuple(obs['stack']), street_bets=tuple(obs['street_bet']),
        contributed=tuple(obs['total_bet']), folded=tuple(obs['folded']), history=history,
        dealer=obs['order'][0], small_blind_seat=obs['order'][1], big_blind_seat=obs['order'][2],
        small_blind=1,big_blind=2,alive_at_hand_start=(True,)*6, pot=obs['pot'],
        legal_actions=actions, hand_number=1, hole_cards=holes[p])
    proxy = SimpleNamespace(observation=lambda:local, initial=(100,)*6,
        player_ids=(0,1,2,0,1,2),hand=SimpleNamespace(_hole=holes))
    v = encode(proxy, mode)
    if tuple(v.mask) != tuple(legal):
        raise RuntimeError(f'Local encoder/common action-mask mismatch: {v.mask} vs {legal}')
    return v


class Policy:
    def __init__(self, mode, model_path):
        import torch
        from tournament_models import model_from_checkpoint
        self.mode = mode
        self.share = mode in 'BDE'
        data = torch.load(model_path, map_location='cpu', weights_only=True)
        if data['hands'] != 1000000:
            raise RuntimeError(f'{mode}: expected 1,000,000 trained hands')
        self.model = model_from_checkpoint(data, mode).eval()
        self.model.requires_grad_(False)
        self.torch = torch

    def act(self, obs, legal, rng):
        v = adapt(obs, legal, self.mode)
        torch = self.torch
        with torch.inference_mode():
            # Same actor, zero central signal, legal mask as in TeamModel.forward.
            x = torch.tensor(v.local + (0.,)*8, dtype=torch.float32)
            logits, _ = self.model.locals[v.local_index](x)
            probs = torch.softmax(logits.masked_fill(~torch.tensor(legal,dtype=torch.bool),float('-inf')),dim=-1).tolist()
        action = rng.choices(range(4), weights=probs, k=1)[0]
        if not legal[action]:
            raise RuntimeError('Illegal sampled action')
        return action


def setup(code, engine):
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(code))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import holdem_common
    if holdem_common.VERSION != '1.0.0':
        raise RuntimeError('Unexpected common engine version')
    if not Path(holdem_common.__file__).resolve().is_relative_to(Path(engine).resolve()):
        raise RuntimeError('Unexpected common engine import location')


def run_match(task):
    x,y,deals,seed,code,engine,models = task
    from holdem_common.bots import BOTS as common_bots
    from holdem_common.match import duplicate_match, Timed
    a = Timed(Policy(x, Path(models)/x/'main_final.pt'))
    b = Timed(Policy(y, Path(models)/y/'main_final.pt') if y in MODES else common_bots[y]())
    start=time.perf_counter()
    res=duplicate_match(a,b,deals,seed)
    elapsed=time.perf_counter()-start
    bb=float(res['bb100']); half=float(res['ci95'])
    return dict(a=x,b=y,bb100=bb,ci95_low=bb-half,ci95_high=bb+half,
                deals=deals,hands=2*deals,seed=seed,elapsed_seconds=elapsed,
                a_act_ms=a.mean_ms() if a.calls>100 else None,b_act_ms=b.mean_ms() if b.calls>100 else None,
                status=STATUS)


def write_csv(path, rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--code',type=Path,default=Path('nashpg_main_v1'))
    p.add_argument('--models',type=Path,default=Path('results/pr11_main_v1'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true',help='2 duplicate deals per match; separate output')
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    a=p.parse_args()
    code,engine,models,out=[x.resolve() for x in (a.code,a.engine,a.models,a.out)]
    deals=2 if a.smoke else 10000
    engine_hashes=check_engine(engine)
    source_hashes={}
    weight_hashes={}
    training_rows=[]
    for m in MODES:
        d=models/m
        cfg=json.loads((d/'config.json').read_text(encoding='utf-8-sig'))
        if cfg['mode']!=m or cfg['seed']!=42 or cfg['alpha']!=0.2:
            raise RuntimeError('Unexpected training config: '+m)
        done=json.loads((d/'completed.json').read_text(encoding='utf-8-sig'))
        if done['hands']!=1000000: raise RuntimeError('Incomplete training: '+m)
        training_rows.append(done)
        for name,expected in cfg['source_hashes'].items():
            file=code/name
            if not file.exists():
                # Unit test file not needed at inference; may be removed after training.
                if name=='test_pr11_draft.py': continue
                raise RuntimeError('Training source missing: '+name)
            actual=sha(file)
            if actual!=expected: raise RuntimeError('Training source hash mismatch: '+name)
            source_hashes[name]=actual
        weight_hashes[m]=sha(d/'main_final.pt')
    plan=dict(engine_commit=PIN,engine_hashes=engine_hashes,source_hashes=source_hashes,
              weight_hashes=weight_hashes,evaluator_sha256=sha(__file__),seed=1000,deals=deals,
              smoke=a.smoke,status=STATUS)
    out.mkdir(parents=True,exist_ok=True)
    planpath=out/'plan.json'
    if planpath.exists():
        if json.loads(planpath.read_text(encoding='utf-8'))!=plan:
            raise RuntimeError('Existing output plan differs. Use a new --out directory.')
    else: atomic_json(planpath,plan)
    write_csv(out/'training_summary_reconstructed.csv',training_rows)
    pairs=list(itertools.combinations(MODES,2))+[(m,b) for m in MODES for b in BOTS]
    rows={}; pending=[]
    for x,y in pairs:
        path=out/f'{x}_vs_{y}.json'
        if path.exists():
            r=json.loads(path.read_text(encoding='utf-8'))
            if (r['a'],r['b'],r['deals'],r['seed'])!=(x,y,deals,1000): raise RuntimeError('Bad saved result')
            rows[x,y]=r
        else: pending.append((x,y,deals,1000,str(code),str(engine),str(models)))
    print(f'{len(rows)}/33 existing; {len(pending)} remaining; {2*deals*len(pairs):,} hands total; no training',flush=True)
    # Process initializer sets threads once; each worker may run several matches.
    with ProcessPoolExecutor(max_workers=a.workers, initializer=setup, initargs=(str(code),str(engine))) as pool:
        futures={pool.submit(run_match,t):(t[0],t[1]) for t in pending}
        for f in as_completed(futures):
            x,y=futures[f]; r=f.result()
            atomic_json(out/f'{x}_vs_{y}.json',r); rows[x,y]=r
            print(f'{len(rows):2}/33 {x} vs {y}: {r["bb100"]:+.2f} BB/100, {r["elapsed_seconds"]:.1f}s',flush=True)
    if any(sha(models/m/'main_final.pt')!=weight_hashes[m] for m in MODES):
        raise RuntimeError('Model file changed during evaluation')
    aggregate(out,[rows[pair] for pair in pairs],deals,a.smoke)

if __name__=='__main__':
    main()
