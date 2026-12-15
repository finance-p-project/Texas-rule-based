"""Pick the entry: league between the trained types plus the common validation against the fixed bots.

    python -m holdem_mappo.league --root runs_nl --workers 4

Rules (docs/common_match_rules.md, section 6): duplicate evaluation, 10,000 deals per pairing,
validation seed 1000. The entry is the type with the best mean BB/100 in the internal league;
a tie is broken by the mean against the three fixed bots.
"""
import os

# The rules time act() on one thread: keep numpy's BLAS single-threaded (must be set before numpy loads).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

from holdem_common import BOTS, VERSION as ENGINE_VERSION
from holdem_common.match import Timed, duplicate_match
from .policy import MappoTeam
from .ppo import TYPES


def _load(name, root, seed):
    if name in BOTS:
        return BOTS[name]()
    return MappoTeam(Path(root) / f"{name}_s{seed}" / "final_policy.pt")


def _pair(args):
    import torch
    torch.set_num_threads(1)
    x, y, root, train_seed, deals, seed = args
    a = Timed(_load(x, root, train_seed))
    r = duplicate_match(a, _load(y, root, train_seed), deals, seed)
    return x, y, r, a.mean_ms()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs_nl")
    p.add_argument("--train-seed", type=int, default=42)
    p.add_argument("--deals", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1000, help="validation seed (not the tournament seed)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=None, help="default <root>/league")
    args = p.parse_args(argv)
    out = args.out or Path(args.root) / "league"
    out.mkdir(parents=True, exist_ok=True)
    types = [t for t in TYPES if (Path(args.root) / f"{t}_s{args.train_seed}" / "final_policy.pt").exists()]
    if len(types) < 2:
        raise SystemExit(f"need at least two finished types under {args.root}, found {types}")
    jobs = [(x, y, args.root, args.train_seed, args.deals, args.seed)
            for i, x in enumerate(types) for y in types[i + 1:]]
    jobs += [(x, b, args.root, args.train_seed, args.deals, args.seed) for x in types for b in BOTS]
    t0 = time.time()
    with Pool(args.workers) as pool:
        done = pool.map(_pair, jobs, chunksize=1)

    rows, internal, bots, act_ms = [], {t: [] for t in types}, {t: [] for t in types}, {}
    for x, y, r, ms in done:
        rows.append({"a": x, "b": y, "a_bb100": round(r["bb100"], 3), "ci95": round(r["ci95"], 3),
                     "deals": r["deals"], "seed": r["seed"]})
        act_ms[x] = ms
        if y in BOTS:
            bots[x].append(r["bb100"])
        else:
            internal[x].append(r["bb100"])
            internal[y].append(-r["bb100"])
    score = {t: sum(internal[t]) / len(internal[t]) for t in types}
    vs_bots = {t: sum(bots[t]) / len(bots[t]) for t in types}
    ranking = sorted(types, key=lambda t: (score[t], vs_bots[t]), reverse=True)
    eval_hands = len(jobs) * args.deals * 2
    with (out / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "league.json").write_text(json.dumps({
        "engine_version": ENGINE_VERSION, "deals_per_pairing": args.deals, "seed": args.seed,
        "evaluation_hands": eval_hands, "internal_mean_bb100": score, "vs_bots_mean_bb100": vs_bots,
        "act_mean_ms": act_ms, "ranking": ranking, "entry": ranking[0]}, indent=2), encoding="utf8")

    cell = {(r["a"], r["b"]): r for r in rows}
    print(f"{'':6s}" + "".join(f"{y:>16s}" for y in types + list(BOTS)) + f"{'league':>10s}{'bots':>10s}{'act ms':>8s}")
    for x in ranking:
        line = f"{x:6s}"
        for y in types + list(BOTS):
            if x == y:
                line += f"{'-':>16s}"
            elif (x, y) in cell:
                line += f"{cell[(x, y)]['a_bb100']:+8.1f} +-{cell[(x, y)]['ci95']:5.1f}"
            else:
                line += f"{-cell[(y, x)]['a_bb100']:+8.1f} +-{cell[(y, x)]['ci95']:5.1f}"
        print(line + f"{score[x]:+10.1f}{vs_bots[x]:+10.1f}{act_ms[x]:8.3f}")
    print(f"entry: {ranking[0]}   ({eval_hands:,} evaluation hands in {time.time() - t0:.0f}s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
