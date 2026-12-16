"""Train all six PPO-Clip types, CPU only, with bounded budget and resume."""
import argparse,csv,hashlib,json,math,os,platform,random,subprocess,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import numpy as np
from holdem_common import BOTS,BB,new_deal,play_hand
from .model import (MODES,CONFIG,DIM,HIDDEN,ENTROPY,CLIP,EPOCHS,MINIBATCH,FORMAT,
                    Learner,FrozenPolicy,actor_arrays,read_actors,save_policy)
from .provenance import ROOT,check_engine,ENGINE_COMMIT

SEED=42; BATCH=256; REFRESH=1024; HISTORY_INTERVAL=16384; POOL_SIZE=4
CHECKPOINT_EVERY=8192; TOTAL_CAP=7_000_000; TIME_CAP=12*3600
LR_START=3e-4; LR_END=1e-4

def atomic_json(path,data):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def budget_change(root, key, increment):
    """Lock a common ledger. Reserve work before a checkpoint block; uncompleted reservations
    are retained if interrupted, conservatively counting any repeated work against 7m."""
    import fcntl  # macOS/Linux
    root.mkdir(parents=True,exist_ok=True)
    with (root/"budget.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/"budget.json"
        data=json.loads(path.read_text()) if path.exists() else {"limit":TOTAL_CAP,"reservations":{}}
        previous=data["reservations"].get(key,0)
        total=sum(data["reservations"].values())+increment
        if total>TOTAL_CAP or previous+increment<0:
            raise RuntimeError(f"Budget would be {total:,}, capped at {TOTAL_CAP:,}.")
        data["reservations"][key]=previous+increment
        data["total_reserved"]=total
        atomic_json(path,data)
        return total

def source_hash():
    h=hashlib.sha256()
    for f in sorted((ROOT/"ppo_common").glob("*.py")):
        h.update(f.name.encode()+b"\0"+f.read_bytes())
    return h.hexdigest()

def device(workers):
    def sysctl(key):
        try:return subprocess.check_output(["sysctl","-n",key],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):return ""
    cpu=sysctl("machdep.cpu.brand_string") or platform.processor()
    if not cpu and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):cpu=line.split(":",1)[1].strip();break
    mem=sysctl("hw.memsize")
    if not mem and Path("/proc/meminfo").exists():
        mem=str(int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])*1024)
    return {"cpu":cpu or platform.machine(),"logical_cpu":os.cpu_count(),"memory_bytes":int(mem) if mem.isdigit() else None,
            "platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,
            "blas_threads":1,"parallel_worker_limit":workers,"device":"CPU"}

def tuples(v):
    return tuple(tuples(x) for x in v) if isinstance(v,list) else v

def rng_bundle():
    return (random.Random(SEED),random.Random(SEED+101),random.Random(SEED+202),
            random.Random(SEED+303),np.random.default_rng(SEED+404))

def save_checkpoint(path, learner, latest, pool, rngs, meta):
    arrays={}
    for i,n in enumerate(learner.nets):
        for key in ("actor","critic","am","av","cm","cv"):
            for j,p in enumerate(getattr(n,key)):arrays[f"net_{i}_{key}_{j}"]=p
        arrays[f"net_{i}_t"]=np.array(n.t)
    arrays.update(actor_arrays(latest,"latest"))
    for i,a in enumerate(pool):arrays.update(actor_arrays(a,f"pool_{i}"))
    for r,n in zip(rngs[:4],("deal","own","opp","choice")):
        meta[n+"_rng"]=r.getstate()
    meta["numpy_rng"]=rngs[4].bit_generator.state
    meta["pool_size"]=len(pool)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:np.savez(f,meta=json.dumps(meta,allow_nan=False),**arrays)
    os.replace(tmp,path)

def load_checkpoint(path,mode,config):
    learner=Learner(mode,SEED);rngs=rng_bundle()
    with np.load(path,allow_pickle=False) as d:
        meta=json.loads(d["meta"].item())
        if meta["config"]!=config:raise ValueError("checkpoint configuration changed; do not overwrite")
        for i,n in enumerate(learner.nets):
            for key in ("actor","critic","am","av","cm","cv"):
                target=getattr(n,key)
                for j,p in enumerate(target):
                    src=d[f"net_{i}_{key}_{j}"]
                    if not np.isfinite(src).all() or src.shape!=p.shape:raise ValueError("bad checkpoint")
                    p[:]=src
            n.t=int(d[f"net_{i}_t"].item())
        latest=FrozenPolicy(mode,read_actors(d,mode,"latest"))
        pool=[FrozenPolicy(mode,read_actors(d,mode,f"pool_{i}")) for i in range(meta["pool_size"])]
    for r,n in zip(rngs[:4],("deal","own","opp","choice")):r.setstate(tuples(meta[n+"_rng"]))
    rngs[4].bit_generator.state=meta["numpy_rng"]
    return learner,latest,pool,rngs,meta

def write_trace(path,rows):
    if not rows:return
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def train_mode(mode,profile,root,config,workers):
    root=Path(root);folder=root/profile/mode;folder.mkdir(parents=True,exist_ok=True)
    done_path=folder/"done.json";checkpoint=folder/"checkpoint.npz"
    if done_path.exists():
        d=json.loads(done_path.read_text())
        if d["config"]!=config:raise ValueError("completed run configuration mismatch")
        print(f"[{mode}] Already complete ({d['hands']:,}); skipping",flush=True);return d
    # One process for this type; independent lock prevents two terminals running it.
    import fcntl
    with (folder/"run.lock").open("a+") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f"{mode} is already running")
        if done_path.exists():return json.loads(done_path.read_text())
        return _train_locked(mode,profile,root,folder,checkpoint,done_path,config,workers)

def _train_locked(mode,profile,root,folder,checkpoint,done_path,config,workers):
    key=f"{profile}/{mode}";target=config["hands"];warmup=config["warmup"]
    initial=Learner(mode,SEED)
    if checkpoint.exists():
        learner,latest,pool,rngs,meta=load_checkpoint(checkpoint,mode,config)
    else:
        learner=Learner(mode,SEED); latest=learner.snapshot();pool=[];rngs=rng_bundle()
        meta={"config":config,"mode":mode,"hands":0,"decisions":0,"elapsed":0.0,
              "trace":[],"sessions":[],"opponents":dict(bot=0,latest=0,historical=0)}
    deal_rng,own_rng,opp_rng,choose_rng,shuffle_rng=rngs
    hands=meta["hands"];prior=float(meta["elapsed"]);started=time.monotonic()
    meta["sessions"].append({"starting_hands":hands,**device(workers)})
    bots=[cls() for cls in BOTS.values()]
    print(f"[{mode}] {profile}: {hands:,}/{target:,} hands | CPU",flush=True)
    reason="hands_completed"
    while hands<target:
        if prior+time.monotonic()-started>=TIME_CAP-10:reason="time_limit";break
        count=min(CHECKPOINT_EVERY,target-hands)
        budget_change(root,key,count)
        block_start=hands;score=0.;ent_sum=0.;clip_sum=0.;decision_count=0
        while hands<block_start+count:
            batch=min(BATCH,block_start+count-hands)
            played=0
            for _ in range(batch):
                if hands%REFRESH==0:latest=learner.snapshot()
                if hands>0 and hands%HISTORY_INTERVAL==0:
                    pool.append(latest);pool=pool[-POOL_SIZE:]
                if hands<warmup:
                    opponent=choose_rng.choice(bots);kind="bot"
                else:
                    u=choose_rng.random()
                    if u<.15:opponent=choose_rng.choice(bots);kind="bot"
                    elif u<.40 and pool:opponent=choose_rng.choice(pool);kind="historical"
                    else:opponent=latest;kind="latest"
                side=hands%2
                deal=new_deal(deal_rng)
                if side==0:result=play_hand((learner,opponent),deal,(own_rng,opp_rng))
                else:result=play_hand((opponent,learner),deal,(opp_rng,own_rng))
                score+=sum(result["profit"][side*3:side*3+3])
                meta["opponents"][kind]+=1
                hands+=1;played+=1
                if hands%64==0 and prior+time.monotonic()-started>=TIME_CAP-10:
                    reason="time_limit";break
            lr=LR_START+(LR_END-LR_START)*hands/target
            ent,clip,n=learner.learn(shuffle_rng,lr)
            decision_count+=n;ent_sum+=ent*n;clip_sum+=clip*n
            if reason=="time_limit":break
        used=hands-block_start
        if used<count:budget_change(root,key,used-count)
        meta["hands"]=hands;meta["decisions"]+=decision_count
        meta["elapsed"]=prior+time.monotonic()-started
        meta["trace"].append({"hands":hands,"block_hands":used,"train_team_bb100":100*score/(BB*max(1,used)),
                              "entropy":ent_sum/max(1,decision_count),"clip_fraction":clip_sum/max(1,decision_count),
                              "decisions":meta["decisions"],"elapsed_seconds":round(meta["elapsed"],3),
                              "lr":lr})
        save_checkpoint(checkpoint,learner,latest,pool,rngs,meta)
        write_trace(folder/"train.csv",meta["trace"])
        elapsed=max(1e-6,meta["elapsed"]-prior)
        speed=(hands-meta["sessions"][-1]["starting_hands"])/elapsed
        print(f"[{mode}] {hands:,}/{target:,} ({100*hands/target:.1f}%) | {speed:.0f} hands/s | {meta['elapsed']/60:.1f} min | ETA {(target-hands)/max(speed,1)/60:.1f} min",flush=True)
        if reason=="time_limit":break
    final=learner.snapshot()
    meta["elapsed"]=prior+time.monotonic()-started
    def change(key):
        return float(math.sqrt(sum(float(((p-q)**2).sum()) for n,i in zip(learner.nets,initial.nets)
                                   for p,q in zip(getattr(n,key),getattr(i,key)))))
    result={"format":FORMAT,"mode":mode,"config":config,"hands":hands,"decisions":meta["decisions"],
            "elapsed_seconds":meta["elapsed"],"reason":reason,"opponent_hands":meta["opponents"],
            "actor_change_l2":change("actor"),"critic_change_l2":change("critic"),
            "actor_optimizer_steps":sum(n.t for n in learner.nets),"critic_optimizer_steps":sum(n.t for n in learner.nets),
            "hardware_sessions":meta["sessions"]}
    save_policy(folder/"policy.npz",final,result)
    atomic_json(done_path,result)
    print(f"[{mode}] FINISHED: {hands:,} training hands | {reason} | {meta['elapsed']/60:.1f} min",flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True);g.add_argument("--pilot",action="store_true");g.add_argument("--main",action="store_true")
    parser.add_argument("--engine-confirmed",action="store_true",help="team agreed to the pinned PR #12 commit")
    parser.add_argument("--workers",type=int,default=1,choices=(1,2,3))
    args=parser.parse_args()
    commit=check_engine()
    if args.main and not args.engine_confirmed:
        parser.error("Confirm the team uses the pinned common engine, then supply --engine-confirmed. Pilot is allowed.")
    profile="pilot" if args.pilot else "main"
    root=ROOT/"runs";root.mkdir(exist_ok=True)
    config={"profile":profile,"hands":2048 if args.pilot else 1_000_000,
            "warmup":256 if args.pilot else 20_000,"seed":SEED,"engine_commit":commit,"engine_version":"1.0.0",
            "dim":DIM,"hidden":HIDDEN,"batch":BATCH,"snapshot_interval":REFRESH,"historical_interval":HISTORY_INTERVAL,
            "historical_pool_size":POOL_SIZE,"checkpoint_interval":CHECKPOINT_EVERY,
            "epochs":EPOCHS,"minibatch":MINIBATCH,"clip":CLIP,"entropy":ENTROPY,"learning_rate_start":LR_START,
            "learning_rate_end":LR_END,"gamma":1,"opponent_mix":{"latest":.60,"historical":.25,"bot":.15},
            "reward":"individual profit/BB or team sum/(3*BB)","actor_critic_info":"same type-allowed observation",
            "central_network":False,"code_sha256":source_hash()}
    profile_dir=root/profile;profile_dir.mkdir(exist_ok=True)
    config_path=profile_dir/"settings.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:raise SystemExit("Existing run settings differ; preserve results and do not restart formal types.")
    atomic_json(config_path,config)
    if args.workers==1:
        for mode in MODES:train_mode(mode,profile,root,config,args.workers)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as ex:
            fs=[ex.submit(train_mode,mode,profile,root,config,args.workers) for mode in MODES]
            for f in as_completed(fs): f.result()
    rows=[json.loads((profile_dir/m/"done.json").read_text()) for m in MODES]
    print(f"Completed {profile}: {sum(r['hands'] for r in rows):,} training hands. Next: python -m ppo_common.evaluate --{profile}",flush=True)

if __name__=="__main__":main()
