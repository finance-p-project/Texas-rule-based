"""Cross-play of finished runs: team I of run i vs team C of run j, duplicate deals.

    python -m holdem_ppo.evaluate --runs runs/ippo_s* --deals 10000 --out results/ippo_crossplay.csv

Diagonal (i == j) pairs teams that trained together; off-diagonal pairs never met in training,
so a gap between the two shows how much the result depends on co-adaptation.
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import torch

from .ppo import TeamAgent
from .rollout import NetController, duplicate_match, bb100


def load(run):
    d = torch.load(Path(run) / "final_policies.pt", weights_only=False)
    out = {}
    for team, sd in d["agents"].items():
        agent = TeamAgent(d["obs_dim"], d["critic_dim"], d["config"]["hidden"])
        agent.load_state_dict(sd)
        out[team] = NetController(agent, f"{Path(run).name}:{team}")
    return out, d["config"]["seed"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--deals", type=int, default=10_000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    runs = sorted({r for pattern in args.runs for r in glob.glob(pattern)
                   if (Path(r) / "final_policies.pt").exists()})
    if not runs:
        raise SystemExit("No finished runs (final_policies.pt) matched.")
    teams = {r: load(r) for r in runs}
    rows = []
    for i, ri in enumerate(runs):
        for j, rj in enumerate(runs):
            v = duplicate_match(teams[ri][0]["I"], teams[rj][0]["C"], args.deals, 256, 20_000_000 + i * 997 + j, [i, j])
            m, ci = bb100(v)
            rows.append({"I_run": Path(ri).name, "C_run": Path(rj).name, "same_run": int(i == j),
                         "I_bb100": round(m, 4), "ci95": round(ci, 4)})
            print(f"I {Path(ri).name:>12} vs C {Path(rj).name:>12}: {m:+7.2f} +/- {ci:.2f} BB/100", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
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
