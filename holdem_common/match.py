"""Duplicate evaluation, round-robin league and act() timing for the common engine.

    python -m holdem_common.match --deals 10000 --seed 1000      # the three fixed bots against each other
"""
import argparse
import math
import random
import time

from .bots import BOTS
from .engine import BB, new_deal, play_hand

SKIP_CALLS = 100  # act() calls ignored by the timer as warm-up


class Timed:
    """Wraps a policy and times every act() call (whole call, in milliseconds)."""

    def __init__(self, policy):
        self.policy = policy
        self.share = bool(getattr(policy, "share", False))
        self.calls = 0
        self.total = 0.0
        self.worst = 0.0
        for name in ("begin_hand", "end_hand"):
            if hasattr(policy, name):
                setattr(self, name, getattr(policy, name))

    def act(self, obs, legal, rng):
        t = time.perf_counter()
        a = self.policy.act(obs, legal, rng)
        dt = time.perf_counter() - t
        self.calls += 1
        if self.calls > SKIP_CALLS:
            self.total += dt
            self.worst = max(self.worst, dt)
        return a

    def mean_ms(self):
        n = self.calls - SKIP_CALLS
        return 1000 * self.total / n if n > 0 else float("nan")


def duplicate_match(a, b, n_deals, seed):
    """Policy `a` against policy `b` over `n_deals` deals, each played twice with the teams swapped.

    Returns a's result in BB/100. The 95% interval treats the two games of a deal as one paired sample,
    so at least two deals are required.
    """
    if not isinstance(n_deals, int) or isinstance(n_deals, bool) or n_deals < 2:
        raise ValueError(f"n_deals must be an integer of at least 2, got {n_deals!r}")
    deal_rng = random.Random(seed)
    rng_a, rng_b = random.Random(seed * 1_000_003 + 1), random.Random(seed * 1_000_003 + 2)
    total = total_sq = 0.0
    for _ in range(n_deals):
        deal = new_deal(deal_rng)
        first = play_hand((a, b), deal, (rng_a, rng_b))["profit"]
        second = play_hand((b, a), deal, (rng_b, rng_a))["profit"]
        x = (sum(first[:3]) + sum(second[3:])) / 2
        total += x
        total_sq += x * x
    mean = total / n_deals
    var = (total_sq - n_deals * mean * mean) / (n_deals - 1)
    scale = 100 / BB
    return {"bb100": mean * scale, "ci95": 1.96 * math.sqrt(max(var, 0.0) / n_deals) * scale,
            "deals": n_deals, "seed": seed}


def league(policies, n_deals, seed, timing=False):
    """Round robin between named policies on the same deals. Ranking = mean BB/100 over opponents."""
    names = list(policies)
    pols = {n: Timed(policies[n]) if timing else policies[n] for n in names}
    table = {n: {} for n in names}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            r = duplicate_match(pols[x], pols[y], n_deals, seed)
            table[x][y] = r
            table[y][x] = dict(r, bb100=-r["bb100"])
    score = {n: sum(r["bb100"] for r in table[n].values()) / max(1, len(table[n])) for n in names}
    out = {"table": table, "score": score, "ranking": sorted(names, key=score.get, reverse=True)}
    if timing:
        out["act_ms"] = {n: pols[n].mean_ms() for n in names}
    return out


def print_league(res):
    names = res["ranking"]
    print(f"{'':10s}" + "".join(f"{n:>18s}" for n in names) + f"{'mean':>10s}")
    for x in names:
        cells = "".join(f"{'-':>18s}" if x == y else
                        f"{res['table'][x][y]['bb100']:+9.1f} +-{res['table'][x][y]['ci95']:5.1f} " for y in names)
        print(f"{x:10s}{cells}{res['score'][x]:+10.1f}")
    if "act_ms" in res:
        print("act() mean ms: " + ", ".join(f"{n} {res['act_ms'][n]:.3f}" for n in names))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deals", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()
    if args.deals < 2:
        p.error("--deals must be at least 2")
    t = time.time()
    res = league({n: cls() for n, cls in BOTS.items()}, args.deals, args.seed, timing=True)
    print_league(res)
    hands = args.deals * 2 * 3
    print(f"{hands} hands in {time.time() - t:.1f}s ({hands / (time.time() - t):.0f} hands/s)")


if __name__ == "__main__":
    main()
