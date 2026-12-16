"""Official internal league and fixed-bot validation (frozen policies, seed 1000)."""
import argparse,csv,json,time,shutil
from pathlib import Path
import numpy as np
from holdem_common import BOTS
from holdem_common.match import duplicate_match,Timed
from .model import MODES,CONFIG,load_policy
from .provenance import ROOT,check_engine
from .run import atomic_json,write_trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--pilot",action="store_true");g.add_argument("--main",action="store_true")
    args=p.parse_args();check_engine()
    profile="pilot" if args.pilot else "main";root=ROOT/"runs"/profile;out=root/"validation";out.mkdir(parents=True,exist_ok=True)
    deals=64 if args.pilot else 10000;seed=1000
    for m in MODES:
        if not (root/m/"done.json").exists():raise SystemExit(f"Type {m} is not yet complete. Finish training first.")
    import hashlib
    hashes={m:hashlib.sha256((root/m/"policy.npz").read_bytes()).hexdigest() for m in MODES}
    cache_path=out/"matches.json"
    config={"deals_per_pair":deals,"seed":seed,"policy_sha256":hashes,"engine_commit":check_engine()}
    if cache_path.exists():
        cache=json.loads(cache_path.read_text())
        if cache["config"]!=config:raise ValueError("evaluation config or model changed")
    else:cache={"config":config,"matches":{}}
    team={m:load_policy(root/m/"policy.npz") for m in MODES}
    bots={name:cls() for name,cls in BOTS.items()}
    tasks=[("internal",a,b) for i,a in enumerate(MODES) for b in MODES[i+1:]]
    tasks += [("bot",m,b) for m in MODES for b in BOTS]
    for i,(kind,a,b) in enumerate(tasks,1):
        key=f"{kind}:{a}:{b}"
        if key not in cache["matches"]:
            t=time.monotonic()
            r=duplicate_match(team[a],team[b] if kind=="internal" else bots[b],deals,seed)
            cache["matches"][key]={"kind":kind,"left":a,"right":b,"bb100":r["bb100"],"ci95_half_width":r["ci95"],
                                  "deals":deals,"evaluation_hands":2*deals,"elapsed_seconds":time.monotonic()-t}
            atomic_json(cache_path,cache)
        r=cache["matches"][key]
        print(f"[{i}/{len(tasks)}] {kind} {a} vs {b}: {r['bb100']:+.2f} +/-{r['ci95_half_width']:.2f} BB/100",flush=True)
    rows=list(cache["matches"].values());write_trace(out/"matches.csv",rows)
    matrix={m:{} for m in MODES};bot_scores={m:{} for m in MODES}
    for r in rows:
        a,b=r["left"],r["right"]
        if r["kind"]=="internal":
            matrix[a][b]=r["bb100"];matrix[b][a]=-r["bb100"]
        else:bot_scores[a][b]=r["bb100"]
    stats=[]
    for m in MODES:
        d=json.loads((root/m/"done.json").read_text())
        if len(matrix[m])!=5 or len(bot_scores[m])!=3:raise ValueError("missing match")
        stats.append({"model":m,"internal_bb100":sum(matrix[m].values())/5,
                      "bot_bb100":sum(bot_scores[m].values())/3,"training_hands":d["hands"],
                      "training_minutes":d["elapsed_seconds"]/60,"actor_change_l2":d["actor_change_l2"],
                      "critic_change_l2":d["critic_change_l2"]})
    stats.sort(key=lambda r:(-r["internal_bb100"],-r["bot_bb100"],r["model"]))
    for i,r in enumerate(stats,1):r["rank"]=i
    write_trace(out/"rankings.csv",stats)
    write_trace(out/"matrix.csv",[{"model":m,**{k:matrix[m].get(k,"") for k in MODES}} for m in MODES])
    write_trace(out/"bot_scores.csv",[{"model":m,**bot_scores[m]} for m in MODES])
    winner=stats[0]["model"];tie=len(stats)>1 and stats[0]["internal_bb100"]==stats[1]["internal_bb100"] and stats[0]["bot_bb100"]==stats[1]["bot_bb100"]
    # Local inference sanity measurement; official 10ms threshold uses team's common PC.
    # Separate from the fixed 1만-deal selection matches.
    timing=[]
    for mode in MODES:
        timed=Timed(team[mode])
        duplicate_match(timed,BOTS["random"](),128,1001)
        timing.append({"model":mode,"local_mean_act_ms":timed.mean_ms(),"measured_calls":max(0,timed.calls-100),
                       "benchmark_deals":128,"benchmark_seed":1001,"official_measurement":False})
    write_trace(out/"local_act_timing.csv",timing)
    selected={"local_timing_evaluation_hands":len(MODES)*256,"profile":profile,"seed":seed,"deals":deals,"evaluation_hands":sum(r["evaluation_hands"] for r in rows),
              "selection_rule":"internal 5 opponents mean BB/100, then mean versus 3 bots; unresolved exact double tie reported",
              "winner":winner if not tie and not args.pilot else None,"pilot_top_type":winner if args.pilot else None,
              "exact_tie_requires_agreement":tie,"scores":stats,"policy_sha256":hashes}
    atomic_json(out/"selection.json",selected)
    if not tie and not args.pilot:
        sub=root/"submission";sub.mkdir(exist_ok=True)
        shutil.copy2(root/winner/"policy.npz",sub/"policy.npz")
        shutil.copy2(root/winner/"done.json",sub/"training_metadata.json")
        shutil.copy2(out/"selection.json",sub/"selection.json")
        shutil.copy2(out/"rankings.csv",sub/"rankings.csv")
    print(f"\n{profile.upper()} results:",flush=True)
    for r in stats:print(f"{r['rank']}. {r['model']} {r['internal_bb100']:+.2f} (bots {r['bot_bb100']:+.2f})",flush=True)
    print(f"Selection evaluation hands: {selected['evaluation_hands']:,}; additional local timing {selected['local_timing_evaluation_hands']:,}; saved {out}",flush=True)
    if args.pilot:print("Pilot is a run check, NOT official representative selection.",flush=True)
    elif tie:print("Exact double tie: ask team to resolve before submission.",flush=True)
    else:print(f"Representative: {winner}; frozen file runs/main/submission/policy.npz",flush=True)

if __name__=="__main__":main()
