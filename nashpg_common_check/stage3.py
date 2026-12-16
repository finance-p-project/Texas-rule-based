"""Pre-main process-resume and two-worker benchmark. No official training."""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import torch
from .preflight import verify, git
from .stage2 import Trainer, equal, save, write_json, OUT as STAGE2
OUT=Path.cwd()/'results'/'nashpg_common_stage3_v1'
UPDATES=20
SPLIT=10
RESERVED=2*2*UPDATES*64

def worker(mode, name, target, resume):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_available()
    verify()
    path=OUT/(name+'_'+mode+'.pt')
    if resume:
        trainer=Trainer.restore(torch.load(path,map_location='cpu',weights_only=True))
        assert trainer.n==SPLIT*64 and trainer.u==SPLIT
    else:
        assert not path.exists()
        trainer=Trainer(mode)
    start=time.perf_counter()
    while trainer.u<target: trainer.one_update()
    save(path,trainer.state())
    print(dict(mode=mode,phase=name,updates=trainer.u,hands=trainer.n,seconds=time.perf_counter()-start),flush=True)

def run(jobs):
    start=time.perf_counter(); processes=[]
    try:
        for mode,name,target,resume in jobs:
            cmd=[sys.executable,'-m','nashpg_common_check.stage3','--worker',mode,name,str(target)]
            if resume: cmd.append('--resume')
            processes.append(subprocess.Popen(cmd))
        for p in processes:
            if p.wait(timeout=600)!=0: raise RuntimeError('Worker failed; do not rerun automatically')
    finally:
        for p in processes:
            if p.poll() is None: p.kill(); p.wait()
    return time.perf_counter()-start

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',nargs=3); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if a.worker:
        m,n,t=a.worker
        assert m in ('A','B') and n in ('serial','parallel') and int(t) in (SPLIT,UPDATES)
        assert OUT.is_dir()
        worker(m,n,int(t),a.resume); return
    hashes=verify()
    prior=json.loads((STAGE2/'budget.json').read_text(encoding='utf8'))
    assert prior['completed'] and prior['total_pre_main_hands']==9600 and prior['engine_hashes']==hashes
    OUT.mkdir(parents=True,exist_ok=False)
    budget=dict(previous_training_hands=9600,reserved_training_hands=RESERVED,completed=False,main_hands=0,engine_commit=git('rev-parse','HEAD'),engine_hashes=hashes,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    write_json(OUT/'budget.json',budget)
    serial=sum(run([(m,'serial',UPDATES,False)]) for m in 'AB')
    first=run([(m,'parallel',SPLIT,False) for m in 'AB'])
    second=run([(m,'parallel',UPDATES,True) for m in 'AB'])
    for m in 'AB':
        x=torch.load(OUT/f'serial_{m}.pt',map_location='cpu',weights_only=True)
        y=torch.load(OUT/f'parallel_{m}.pt',map_location='cpu',weights_only=True)
        assert x['n']==y['n']==UPDATES*64 and equal(x,y),m+' state mismatch'
    assert verify()==hashes
    report=dict(serial_seconds=serial,parallel_seconds=first+second,serial_hps=2*UPDATES*64/serial,parallel_hps=2*UPDATES*64/(first+second),process_resume_equal=True,training_hands=RESERVED)
    write_json(OUT/'report.json',report)
    budget.update(completed=True,actual_training_hands=RESERVED,total_pre_main_hands=9600+RESERVED); write_json(OUT/'budget.json',budget)
    print(report,flush=True)
    print(f'PASS: stage3; {RESERVED} training hands; cumulative {9600+RESERVED}; NOT main training',flush=True)
if __name__=='__main__': main()
