"""Recovery only for the documented C/D Windows write failures. Run from repo root."""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

OLD=Path('results/nashpg_common_main_v1')
NEW=Path('results/nashpg_common_recovery_v1')
# (checkpoint hands, actual completed hands, elapsed at failure)
REC={'C':(236800,241280,1377.390000000014),'D':(51200,54400,358.98400000002584)}
CAP=1_000_000
PRIOR=22400

def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def retry(fn):
    for i in range(12):
        try: return fn()
        except PermissionError:
            if i==11: raise
            time.sleep(min(.05*2**i,1.0))

def atomic(path, writer):
    # Unique temp in same directory. Never remove the previous good file.
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    os.close(fd); tmp=Path(name)
    try:
        retry(lambda: writer(tmp))
        retry(lambda: os.replace(tmp,path))
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass

def write(path,obj): atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'))
def save(path,obj):
    import torch
    atomic(path,lambda p:torch.save(obj,p))

def spec(m):
    ck,actual,elapsed=REC.get(m,(0,0,0.0))
    lost=actual-ck
    return dict(checkpoint_hands=ck,prior_actual_hands=actual,lost_hands=lost,prior_elapsed_seconds=elapsed,target=CAP-lost)

def check_inputs():
    import torch
    from nashpg_common_check import main_train as mt
    engine=mt.verify(); source=mt.hashes(); plan=read(OLD/'plan.json')
    assert plan['engine_hashes']==engine and plan['source_hashes']==source
    assert plan['reserved_training_hands']==6*CAP and plan['previous_training_hands']==PRIOR and not plan['smoke'] and plan['seed']==42
    assert not NEW.exists(), 'Recovery directory already exists: do not run again.'
    for m in 'AB':
        done=read(OLD/m/'completed.json'); ledger=read(OLD/m/'ledger.json')
        assert done['hands']==ledger['completed_hands']==CAP and ledger['status']=='finished' and not done['smoke']
        final=torch.load(OLD/m/'main_final.pt',map_location='cpu',weights_only=True)
        assert final['hands']==CAP and final['mode']==m and not final['smoke']
        mt.model_from_checkpoint(final,m)
    for m in 'CD':
        s=spec(m); out=OLD/m; cfg=read(out/'config.json')
        assert {k:v for k,v in cfg.items() if k!='architecture'}==mt.config(m,False,engine,source)
        ck=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
        t=ck['trainer']; assert t['mode']==m and t['n']==s['checkpoint_hands'] and t['u']*64==t['n'] and sum(t['kinds'].values())==t['n']
        assert ck['elapsed_seconds']<=s['prior_elapsed_seconds']
        ledger=read(out/'ledger.json'); tmp=read(out/'ledger.tmp')
        if m=='C':
            assert ledger['status']=='running' and ledger['completed_hands']==s['prior_actual_hands'] and tmp['status']=='in_flight' and tmp['completed_hands']==s['prior_actual_hands'] and tmp['reserved_upper']==s['prior_actual_hands']+64
        else:
            assert ledger['status']=='in_flight' and ledger['reserved_upper']==s['prior_actual_hands'] and tmp['status']=='running' and tmp['completed_hands']==s['prior_actual_hands']
        with (out/'train.csv').open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
        assert len(rows)==s['prior_actual_hands']//64 and all(int(r['hands'])==64*(i+1) and int(r['update'])==i+1 for i,r in enumerate(rows))
        assert not (out/'completed.json').exists()
        torch.set_num_threads(1)
        restored=mt.MainTrainer.restore(t)
        assert mt.equal(restored.state(),t)
        print(m,s, 'checkpoint restore verified',flush=True)
    assert all(not (OLD/m).exists() for m in 'EF')
    print('PASS: original source, engine, A/B finals, C/D ledgers and checkpoints; 0 hands',flush=True)
    return plan

def worker(m):
    start=time.monotonic()
    import torch
    from nashpg_common_check import main_train as mt
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    plan=read(NEW/'plan.json'); engine=mt.verify(); source=mt.hashes()
    assert engine==plan['engine_hashes'] and source==plan['source_hashes'] and digest(Path(__file__))==plan['recovery_sha256']
    s=spec(m); assert s==plan['recovery'][m]
    out=NEW/m; out.mkdir(exist_ok=False)
    if m in REC:
        saved=torch.load(OLD/m/'checkpoint.pt',map_location='cpu',weights_only=True)
        assert digest(OLD/m/'checkpoint.pt')==plan['checkpoint_sha256'][m]
        trainer=mt.MainTrainer.restore(saved['trainer']); assert trainer.n==s['checkpoint_hands']
        cfg=read(OLD/m/'config.json')
        with (OLD/m/'train.csv').open(newline='',encoding='utf8') as f, (out/'train.csv').open('x',newline='',encoding='utf8') as g:
            rows=csv.DictReader(f); w=csv.DictWriter(g,fieldnames=rows.fieldnames); w.writeheader()
            for row in rows:
                if int(row['hands'])<=trainer.n: w.writerow(row)
    else:
        trainer=mt.MainTrainer(m); cfg=mt.config(m,False,engine,source); cfg['architecture']=trainer.model.describe()
    target=s['target']; lost=s['lost_hands']; elapsed=s['prior_elapsed_seconds']; deadline=start+mt.LIMIT-elapsed
    cfg=dict(cfg,target=target,recovery=s,recovery_sha256=plan['recovery_sha256']); write(out/'config.json',cfg)
    def spent(): return elapsed+time.monotonic()-start
    def ledger(status,upper=None):
        write(out/'ledger.json',dict(status=status,completed_hands=trainer.n,reserved_upper=trainer.n if upper is None else upper,actual_completed_hands=trainer.n+lost,actual_reserved_upper=(trainer.n if upper is None else upper)+lost,lost_hands=lost,elapsed_seconds=spent()))
    def checkpoint(status):
        save(out/'checkpoint.pt',dict(trainer=trainer.state(),elapsed_seconds=spent()))
        ledger(status)
    checkpoint('running')
    with (out/'train.csv').open('a',newline='',encoding='utf8') as f:
        writer=None
        while trainer.n<target and mt.may_start(time.monotonic(),deadline):
            if (out/'STOP').exists():
                checkpoint('paused'); return 75
            ledger('in_flight',trainer.n+mt.batch_count(trainer.n,target))
            row,updated=trainer.one_batch(target,mt.MAIN_WARMUP,deadline)
            if updated:
                row.update(elapsed_seconds=spent(),hands_per_second=trainer.n/max(spent(),1e-9))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    if f.tell()==0: writer.writeheader()
                writer.writerow(row); f.flush()
            ledger('running')
            if trainer.u%100==0 or trainer.n==target:
                checkpoint('running'); print(m,row,flush=True)
            if not updated: break
    checkpoint('finished')
    final=dict(mode=m,hidden=trainer.model.hidden,model=trainer.model.state_dict(),hands=trainer.n,config=cfg,smoke=False)
    save(out/'main_final.pt',final)
    restored=mt.model_from_checkpoint(torch.load(out/'main_final.pt',map_location='cpu',weights_only=True),m)
    assert mt.equal(restored.state_dict(),trainer.model.state_dict()) and mt.verify()==engine and mt.hashes()==source
    assert trainer.n+lost<=CAP and spent()<=mt.LIMIT
    result=dict(mode=m,hands=trainer.n,actual_training_hands=trainer.n+lost,lost_hands=lost,updates=trainer.u,elapsed_seconds=spent(),stop_reason='hand_limit' if trainer.n==target else 'time_limit',opponent_counts=dict(trainer.kinds),smoke=False)
    write(out/'completed.json',result); print(result,flush=True); return 0

def launch():
    plan=check_inputs()
    NEW.mkdir(exist_ok=False)
    plan=dict(plan,recovery={m:spec(m) for m in 'CDEF'},recovery_sha256=digest(Path(__file__)),checkpoint_sha256={m:digest(OLD/m/'checkpoint.pt') for m in 'CD'},original_directory=str(OLD))
    write(NEW/'plan.json',plan)
    for m in 'AB':
        shutil.copytree(OLD/m,NEW/m)
        shutil.copy2(OLD/(m+'.log'),NEW/(m+'.log'))
    for pair in ('CD','EF'):
        jobs=[]
        try:
            for m in pair:
                log=(NEW/(m+'.log')).open('x',encoding='utf8')
                try: p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',m],stdout=log,stderr=subprocess.STDOUT)
                except BaseException: log.close(); raise
                jobs.append((m,p,log)); print('Started',m,flush=True)
            codes=[]
            for m,p,log in jobs:
                code=p.wait(); codes.append(code); print(m,'exit',code,flush=True)
            if any(codes): raise SystemExit('Pair stopped. Preserve both directories; no automatic restart.')
        finally:
            for m,p,log in jobs:
                if p.poll() is None: p.terminate(); p.wait()
                log.close()
    rows=[read(NEW/m/'completed.json') for m in 'ABCDEF']
    model_hands=sum(r['hands'] for r in rows); actual=sum(r.get('actual_training_hands',r['hands']) for r in rows)
    assert actual<=6*CAP and model_hands==actual-7680
    write(NEW/'budget.json',dict(plan,completed=True,actual_training_hands=actual,model_hands=model_hands,lost_hands=7680,total_training_hands=PRIOR+actual,rows=rows))
    print(f'PASS: recovery; model hands={model_hands}; actual main hands={actual}; cumulative={PRIOR+actual}',flush=True)

def self_test():
    from unittest.mock import patch
    assert spec('C')['target']==995520 and spec('D')['target']==996800
    assert sum(spec(m)['target']+spec(m)['lost_hands'] for m in 'ABCDEF')==6000000
    assert all((spec(m)['target']-spec(m)['checkpoint_hands'])%64==0 for m in 'CDEF')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'ledger.json'; write(p,{'old':1}); real=os.replace; calls=[]
        def flaky(a,b):
            calls.append(1)
            if len(calls)<3: raise PermissionError('simulated Windows sharing violation')
            real(a,b)
        with patch('os.replace',flaky),patch('time.sleep'):
            write(p,{'new':2})
        assert len(calls)==3 and read(p)=={'new':2}
        with patch('os.replace',side_effect=PermissionError('persistent')),patch('time.sleep'):
            try: write(p,{'bad':3})
            except PermissionError: pass
            else: raise AssertionError('must stop')
        assert read(p)=={'new':2} and len(list(Path(d).iterdir()))==1
    print('PASS: recovery arithmetic, transient and persistent replace errors; 0 training hands')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true'); g.add_argument('--check',action='store_true'); g.add_argument('--run',action='store_true'); g.add_argument('--worker',choices=list('CDEF'))
    a=p.parse_args()
    if a.self_test: self_test()
    elif a.check: check_inputs()
    elif a.run: launch()
    else: raise SystemExit(worker(a.worker))
