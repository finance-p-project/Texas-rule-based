"""How noisy is the team reward compared with the individual reward, for the same decisions?

Each trained type plays itself (both teams use the type's policy) on the same deals.
For every (hand, player) we split the team reward T = (own + rest) / 3 into the player's own
profit and the two teammates' profit, all in big blinds.

    python -m holdem_mappo.reward_noise --root results_nl --hands 20000

Evaluation only: no weights change, so these hands are not training hands.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from holdem_common import BB, new_deal, play_hand
from .policy import MappoTeam


class Recorder:
    def __init__(self, team):
        self.team = team

    def begin_hand(self):
        self.team.begin_hand()
        self.first = {}

    @property
    def share(self):
        return self.team.share

    def act(self, obs, legal, rng):
        a = self.team.act(obs, legal, rng)
        self.first.setdefault(obs["player"], (obs["street"], a, obs["to_call"]))
        return a


def run(args):
    root, kind, hands = args
    path = Path(root) / f"{kind}_s42" / "final_policy.pt"
    pols = (Recorder(MappoTeam(path)), Recorder(MappoTeam(path)))
    deal_rng, rngs = random.Random(777), (random.Random(1), random.Random(2))
    own, rest, fold_first, decided = [], [], [], []
    for _ in range(hands):
        res = play_hand(pols, new_deal(deal_rng), rngs)
        prof = np.asarray(res["profit"], dtype=np.float64) / BB
        first = {**pols[0].first, **pols[1].first}
        for p in range(6):
            mates = [q for q in range(6) if q // 3 == p // 3 and q != p]
            own.append(prof[p])
            rest.append(prof[mates].sum())
            f = first.get(p)
            decided.append(f is not None)
            # folded at the first decision of the hand (preflop, facing a bet): own result is fixed by position
            fold_first.append(f is not None and f[0] == 0 and f[1] == 0)
    own, rest = np.array(own), np.array(rest)
    fold_first, decided = np.array(fold_first), np.array(decided)
    team = (own + rest) / 3
    m = decided
    v_own, v_rest = own[m].var(), rest[m].var()
    cov = np.cov(own[m], rest[m])[0, 1]
    v_sum = (own[m] + rest[m]).var()
    ff = fold_first & m
    return kind, {
        "std_own": float(np.sqrt(v_own)),
        "std_team_x3": float(np.sqrt(v_sum)),
        "corr_own_team": float(np.corrcoef(own[m], team[m])[0, 1]),
        "corr_own_rest": float(cov / np.sqrt(v_own * v_rest)),
        "own_share_of_team_var": float(v_own / v_sum),
        "sample_multiplier": float(v_sum / v_own),
        "fold_first_rate": float(ff.sum() / m.sum()),
        "fold_first_std_own": float(own[ff].std()),
        "fold_first_std_team_x3": float((own[ff] + rest[ff]).std()),
        "decisions": int(m.sum()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs_nl")
    p.add_argument("--hands", type=int, default=20_000)
    p.add_argument("--out", type=Path, default=None, help="default <root>/reward_noise/reward_noise.json")
    args = p.parse_args(argv)
    with Pool(6) as pool:
        out = dict(pool.map(run, [(args.root, k, args.hands) for k in "ABCDEF"]))
    path = args.out or Path(args.root) / "reward_noise" / "reward_noise.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
