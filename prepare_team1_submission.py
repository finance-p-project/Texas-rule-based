"""Prepare official team1 submission from verified local results; never train or push."""
import csv, hashlib, json, math, shutil, subprocess, sys
from pathlib import Path

ROOT=Path('results/nashpg_common_recovery_v1')
EVAL=Path('results/nashpg_common_eval_full_v1')
DEST=Path('tournament/entries/team1')
def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a): return subprocess.check_output(['git',*a],text=True).strip()
def main():
    import torch
    import nashpg_common_eval_v1 as ev
    torch.set_num_threads(1)
    assert not DEST.exists(), 'team1 directory already exists; do not overwrite'
    plan,rows=ev.verify()
    ep=read(EVAL/'plan.json'); summary=read(EVAL/'evaluation_summary.json')
    assert all(ep[k]==v for k,v in plan.items()), 'Evaluation provenance mismatch'
    assert summary['representative_candidate']=='B' and not summary['smoke'] and summary['seed']==1000 and summary['evaluation_hands']==660000 and summary['training_updates']==summary['training_hands']==0
    with (EVAL/'matches.csv').open(newline='',encoding='utf8') as f: matches=list(csv.DictReader(f))
    assert len(matches)==33 and {(r['a'],r['b']) for r in matches}==set(ev.PAIRS)
    for r in matches:
        assert int(r['hands'])==20000 and int(r['deals'])==10000 and int(r['seed'])==1000
        assert all(math.isfinite(float(r[k])) for k in ('bb100','ci95_low','ci95_high'))
    scores={m:[] for m in ev.MODES}
    for r in matches:
        a,b=r['a'],r['b']; v=float(r['bb100'])
        if b in ev.MODES: scores[a].append(v); scores[b].append(-v)
    assert all(len(v)==5 for v in scores.values())
    assert max(scores,key=lambda m:sum(scores[m])/5)=='B'
    commit=git('rev-parse','HEAD')
    for name in [*['nashpg_common_check/'+n for n in plan['source_hashes']], 'nashpg_recover_v1.py','nashpg_common_eval_v1.py']:
        assert git('hash-object',name)==git('rev-parse',commit+':'+name), 'Source not committed exactly: '+name
    cfg=read(ROOT/'B/config.json'); done=read(ROOT/'B/completed.json')
    assert cfg['architecture']['local_agents']==3 and cfg['architecture']['central_signal']==0
    dest=DEST; dest.mkdir(parents=True,exist_ok=False); evidence=dest/'evidence'; evidence.mkdir()
    shutil.copy2(ROOT/'B/main_final.pt',dest/'final_policy.pt')
    assert sha(dest/'final_policy.pt')==plan['weight_hashes']['B']
    (dest/'entry.py').write_text('''"""Frozen Type B policy; same inference implementation as internal evaluation."""\nimport torch\nfrom nashpg_common_check.model import model_from_checkpoint\nfrom nashpg_common_check.policy import Policy\n\ndef load(entry_dir):\n    d = torch.load(entry_dir / "final_policy.pt", map_location="cpu", weights_only=True)\n    if d["mode"] != "B" or d["hands"] != 1000000 or d["smoke"]:\n        raise ValueError("Invalid Team 1 checkpoint")\n    return Policy(model_from_checkpoint(d, "B").eval().requires_grad_(False))\n''',encoding='utf8')
    meta=dict(team=1,team_name='NashPG-B',algorithm='NashPG-inspired PPO',type='B',trained_hands=1000000,total_training_hands=6022400,seed=42,code_commit=commit,engine_version='1.0.0',reward='Individual terminal chip profit / 100',critic='Three independent local actor-critics, shared trunk within each actor-critic, separate value head, same permitted observation as actor',central_coordinator=False,hardware=dict(cpu='Intel Core i7-4750HQ',cores=4,threads=1,concurrent_runs=2,ram_gb=8,run_hours=done['elapsed_seconds']/3600))
    (dest/'entry.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    for name in ('plan.json','budget.json'): shutil.copy2(ROOT/name,evidence/('recovery_'+name))
    for p in EVAL.glob('*.json'): shutil.copy2(p,evidence/('eval_'+p.name))
    for p in EVAL.glob('*.csv'): shutil.copy2(p,evidence/p.name)
    for m in ev.MODES:
        q=evidence/m; q.mkdir()
        for name in ('config.json','completed.json','ledger.json','train.csv'): shutil.copy2(ROOT/m/name,q/name)
    old=Path('results/nashpg_common_main_v1'); q=evidence/'original_failures'; q.mkdir()
    for m in 'CD':
        z=q/m; z.mkdir()
        for name in ('ledger.json','ledger.tmp','train.csv'): shutil.copy2(old/m/name,z/name)
        shutil.copy2(old/(m+'.log'),z/'worker.log')
    (dest/'README.md').write_text('''# Team 1 — NashPG-inspired PPO (B)\n\nOfficial common engine 1.0.0, seed 42. B: three independent actor-critics, teammate cards shared, individual terminal chip profit / 100. No central coordinator. Frozen policy uses the same Policy class as full evaluation, including engine-provided RNG.\n\nRepresentative selected by internal mean BB/100 (+145.960958), ahead of A, C, D, F, E. Full evaluation: 15 internal and 18 fixed-bot matches, 10,000 duplicate deals per match, seed 1000, 660,000 hands, no updates. Smoke evaluation 132 hands is separate. See evidence CSVs for paired 95% intervals. Single training seed; scores do not imply cross-algorithm superiority.\n\nActual official training: 22,400 trials + 6,000,000 main hands = 6,022,400. Windows ledger replacement failures interrupted C and D; restored same-seed checkpoints, with lost 4,480 and 3,200 hands counted in budget. Final C/D models contain 995,520/996,800 hands respectively. A/B/E/F contain 1,000,000 each. Original failure logs retained. Earlier separate local-engine experiments (PR #16) are provisional and not used as weights; exclusion from official budget is subject to the common rules and team confirmation. KL coefficient 0.2 carried over from earlier experiments.\n\nThe source commit in entry.json registers the exact training source after execution (source hashes in evidence). No claim that the commit existed before training. Local validation and GitHub CI results are to be recorded separately.\n''',encoding='utf8')
    manifest={str(p.relative_to(dest)).replace('\\','/'):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (evidence/'SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('PASS: package prepared; no training; no push',flush=True)
if __name__=='__main__': main()
