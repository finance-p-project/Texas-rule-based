"""Fixed 384-hand pre-main smoke test. No main training. Run from repository root."""
import hashlib,json,random,subprocess,time
from pathlib import Path
import torch
import holdem_common as h
from .model import TeamModel,hidden_for_capacity,model_from_checkpoint
from .policy import Policy
from .optimizer import update,frozen
from .observation import encode
PIN='5bd68f7836511b18dda26f8630dfd72d0eb4bb0f'
ROOT=Path.cwd().resolve()
OUT=ROOT/'results'/'nashpg_common_preflight_v1'

def git(*args): return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def verify():
    assert h.VERSION=='1.0.0' and (h.START,h.SB,h.BB)==(100,1,2)
    assert Path(h.__file__).resolve().parent==ROOT/'holdem_common'
    assert not git('diff',PIN,'HEAD','--','holdem_common/')
    assert not git('status','--porcelain','--untracked-files=all','--','holdem_common/')
    hashes={}
    for name in git('ls-tree','-r','--name-only',PIN,'holdem_common').splitlines():
        assert git('hash-object',name)==git('rev-parse',PIN+':'+name),name
        hashes[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return hashes

def collect(model,seed,count):
    p=Policy(model); samples=[]; dealrng=random.Random(seed); rng=random.Random(seed+1); botrng=random.Random(seed+2)
    for n in range(count):
        side=n%2; shares=[False,False]; shares[side]=p.share
        hand=h.Hand(h.new_deal(dealrng),share=shares); trace=[]
        while not hand.done:
            o=hand.observe(); legal=o['legal']
            if o['team']==side:
                v,a,lp,val=p.choose(o,legal,rng)
                assert v.local_index==(0 if model.mode in 'CD' else o['member'])
                assert (o['mate_holes'] is not None)==p.share
                if not p.share: assert not any(v.local[-104:])
                trace.append((v,a,lp,val,o['player']))
            else: a=botrng.choice([i for i,x in enumerate(legal) if x])
            hand.step(a)
        profit=hand.result()['profit']; assert abs(sum(profit))<1e-8
        for v,a,lp,val,q in trace:
            reward=profit[q]/100 if model.mode in 'AB' else sum(profit[3*side:3*side+3])/300
            samples.append((v,a,lp,val,reward,1.))
    return samples

def main():
    assert not torch.cuda.is_available(), 'CPU environment expected'
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    hashes=verify()
    OUT.mkdir(parents=True,exist_ok=False)
    # Conservative reservation: even a crashed test consumes its full allocation.
    (OUT/'budget.json').write_text(json.dumps({'reserved_preflight_hands':384,'main_hands':0,'completed':False,'engine_commit':git('rev-parse','HEAD'),'engine_hashes':hashes},indent=2))
    rows=[]
    for mode in 'ABCDEF':
        start=time.perf_counter(); torch.manual_seed(42)
        model=TeamModel(mode,hidden_for_capacity(mode,'matched'))
        assert len(model.locals)==(1 if mode in 'CD' else 3) and model.central is None
        anchor=frozen(model); opt=torch.optim.Adam(model.parameters(),lr=.0003)
        before=[x.detach().clone() for x in model.parameters()]
        samples=collect(model,42,64)
        metrics=update(model,anchor,opt,samples,alpha=.2,seed=42)
        assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
        assert all(torch.isfinite(x).all() for x in model.parameters())
        path=OUT/(mode+'.pt'); torch.save({'mode':mode,'hidden':model.hidden,'model':model.state_dict(),'hands':64,'smoke':True},path)
        restored=model_from_checkpoint(torch.load(path,map_location='cpu',weights_only=True),mode)
        assert all(torch.equal(a,b) for a,b in zip(model.parameters(),restored.parameters()))
        a=Policy(model.eval()); b=Policy(restored.eval()); deal=h.new_deal(random.Random(17)); hand=h.Hand(deal,share=(a.share,a.share)); o=hand.observe()
        assert a.act(o,o['legal'],random.Random(7))==b.act(o,o['legal'],random.Random(7))
        row={'mode':mode,'hands':64,'samples':len(samples),'seconds':time.perf_counter()-start,**metrics}; rows.append(row); print(row,flush=True)
    verify()
    (OUT/'report.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    (OUT/'budget.json').write_text(json.dumps({'reserved_preflight_hands':384,'actual_training_hands':384,'main_hands':0,'completed':True,'engine_commit':git('rev-parse','HEAD'),'engine_hashes':hashes},indent=2))
    print('PASS: 6-mode preflight; 384 training hands; NOT main training')
if __name__=='__main__': main()
