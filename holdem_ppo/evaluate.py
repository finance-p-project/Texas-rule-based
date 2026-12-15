"""Cross-play of finished runs: team I of run i vs team C of run j, duplicate deals.

    python -m holdem_ppo.evaluate --runs "runs/main/ippo_s*" --deals 10000 --workers 6 --out results/ippo_crossplay.csv

Diagonal (i == j) pairs teams that trained together; off-diagonal pairs never met in training,
so a gap between the two shows how much the result depends on co-adaptation.

Each finished pair is appended to <out>.partial.jsonl, so an interrupted evaluation resumes where
it stopped. Every pair uses its own fixed seeds, so the result does not depend on --workers.
"""
import argparse
import csv
import glob
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .ppo import TeamAgent
from .rollout import NetController, duplicate_match, bb100

_TEAMS = {}


def load(run):
    d = torch.load(Path(run) / "final_policies.pt", weights_only=False)
    out = {}
    for team, sd in d["agents"].items():
        agent = TeamAgent(d["obs_dim"], d["critic_dim"], d["config"]["hidden"])
        agent.load_state_dict(sd)
        out[team] = NetController(agent, f"{Path(run).name}:{team}")
    return out


def _init(runs):
    torch.set_num_threads(1)
    for r in runs:
        _TEAMS[r] = load(r)


def _match(task):
    i, j, ri, rj, deals = task
    v = duplicate_match(_TEAMS[ri]["I"], _TEAMS[rj]["C"], deals, 256, 20_000_000 + i * 997 + j, [i, j])
    m, ci = bb100(v)
    return {"I_run": Path(ri).name, "C_run": Path(rj).name, "same_run": int(i == j),
            "I_bb100": round(m, 4), "ci95": round(ci, 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--deals", type=int, default=10_000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    runs = sorted({r for pattern in args.runs for r in glob.glob(pattern)
                   if (Path(r) / "final_policies.pt").exists()})
    if not runs:
        raise SystemExit("No finished runs (final_policies.pt) matched.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial.jsonl")
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            if r.get("deals") == args.deals:
                done[(r["I_run"], r["C_run"])] = r
    tasks = [(i, j, ri, rj, args.deals) for i, ri in enumerate(runs) for j, rj in enumerate(runs)
             if (Path(ri).name, Path(rj).name) not in done]
    print(f"{len(runs)} runs -> {len(runs) ** 2} pairs; {len(done)} already done, {len(tasks)} to play "
          f"with {args.workers} workers", flush=True)
    t0 = time.time()
    with open(partial, "a", encoding="utf8") as f:
        def record(r):
            r["deals"] = args.deals
            done[(r["I_run"], r["C_run"])] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{len(done)}/{len(runs) ** 2} {time.time() - t0:5.0f}s] I {r['I_run']:>10} vs C {r['C_run']:>10}: "
                  f"{r['I_bb100']:+7.2f} +/- {r['ci95']:.2f} BB/100", flush=True)
        if args.workers > 1 and tasks:
            with Pool(args.workers, initializer=_init, initargs=(runs,)) as pool:
                for r in pool.imap_unordered(_match, tasks):
                    record(r)
        else:
            _init(runs)
            for t in tasks:
                record(_match(t))
    rows = [done[(Path(ri).name, Path(rj).name)] for ri in runs for rj in runs]
    for r in rows:
        r.pop("deals", None)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for label, sel in (("same run (trained together)", 1), ("cross run", 0)):
        vals = np.array([r["I_bb100"] for r in rows if r["same_run"] == sel])
        if len(vals) > 1:
            se = vals.std(ddof=1) / np.sqrt(len(vals))
            print(f"{label}: mean I {vals.mean():+.2f} BB/100, 95% CI +/-{1.96 * se:.2f}, "
                  f"I ahead in {int((vals > 0).sum())}/{len(vals)}")
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
