"""python -m holdem_ppo.selftest  -- engine equivalence, features, training smoke test, resume."""
import csv
import random
import shutil
import tempfile
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

import holdem_marl as hm
from .engine import Table
from .features import (hand_category, encode_obs, encode_global, encode_team, OBS_DIM, GLOBAL_DIM,
                       TEAM_DIM, O_HOLE, preflop)
from .bots import bot_action, BOT_NAMES


def test_engine_matches_reference(n=20_000):
    class Recorder:
        def __init__(self, log):
            self.log = log

        def action(self, state, legal, eps, rng):
            a = rng.choice(legal)
            self.log.append(a)
            return a

    ref_log, new_log = [], []
    models = [Recorder(ref_log) for _ in range(4)]
    dr, ar = random.Random(7), random.Random(8)
    ref = [hm.play_hand(models, dr, ar, 0, "public")[0] for _ in range(n)]
    table, ar2 = Table(random.Random(7)), random.Random(8)
    new = []
    for _ in range(n):
        table.new_hand()
        while not table.done:
            a = ar2.choice(table.legal())
            new_log.append(a)
            table.step(a)
        new.append(sum(table.profit[3:]))
    assert ref_log == new_log, "action sequences differ"
    assert np.allclose(ref, new), "team results differ"
    print(f"  engine: {n:,} hands identical to holdem_marl.play_hand ({len(new_log):,} decisions)")


def test_hand_category():
    rng = random.Random(3)
    for k in (5, 6, 7) * 4000:
        cards = rng.sample(range(52), k)
        assert hand_category(cards) == hm.rank_hand(cards)[0], cards
    assert preflop([48, 49])[0] > 0.84 and preflop([20, 1])[0] < 0.36  # AA vs 72o
    print("  hand category: matches rank_hand on 12,000 random hands")


def _mid_hand_tables(n=300, seed=11):
    rng, out = random.Random(seed), []
    for i in range(n):
        t = Table(random.Random(seed * 1000 + i))
        t.new_hand()
        for _ in range(rng.randrange(12)):
            if t.done:
                break
            t.step(rng.choice(t.legal()))
        if not t.done:
            out.append(t)
    return out


def test_observation():
    for t in _mid_hand_tables():
        pid = t.to_act
        x = encode_obs(t, pid)
        assert x.shape == (OBS_DIM,) and np.isfinite(x).all()
        assert x[O_HOLE:O_HOLE + 52].sum() == 2
        # Actor input must not depend on anybody else's hidden cards.
        others = [p for p in range(6) if p != pid]
        saved = [t.holes[p] for p in range(6)]
        used = set(t.holes[pid] + t.full_board)
        spare = [c for c in range(52) if c not in used]
        random.Random(pid).shuffle(spare)
        for j, p in enumerate(others):
            t.holes[p] = spare[2 * j:2 * j + 2]
        t.cache.clear()
        assert np.array_equal(x, encode_obs(t, pid)), "observation leaks hidden cards"
        g = encode_global(t, pid)
        assert g.shape == (GLOBAL_DIM,) and np.array_equal(g[:OBS_DIM], x)
        assert g[OBS_DIM:].sum() > 0
        t.holes = saved
        t.cache.clear()
        # Team critic: sees the two teammates' hands, never an opponent's.
        tm = encode_team(t, pid)
        assert tm.shape == (TEAM_DIM,) and np.array_equal(tm[:OBS_DIM], x) and tm[OBS_DIM:].sum() > 0
        opp = [p for p in others if (p < 3) != (pid < 3)]
        mates = [p for p in others if (p < 3) == (pid < 3)]
        for j, p in enumerate(opp):
            t.holes[p] = spare[2 * j:2 * j + 2]
        t.cache.clear()
        assert np.array_equal(tm, encode_team(t, pid)), "team critic state leaks opponents' cards"
        t.holes = list(saved)
        t.holes[mates[0]] = [c for c in spare if c not in t.holes[mates[0]]][:2]
        t.cache.clear()
        assert not np.array_equal(tm, encode_team(t, pid)), "team critic state ignores teammates' cards"
        t.holes = saved
        t.cache.clear()
    # Relabelling suits consistently gives the same observation. (Exact when no two of the
    # player's / board cards share a rank; with rank ties the canonical form is approximate.)
    t = next(t for t in _mid_hand_tables(200, seed=5)
             if len(t.board) >= 3 and len({c // 4 for c in t.holes[t.to_act] + t.board}) == 2 + len(t.board))
    pid = t.to_act
    base = encode_obs(t, pid)
    for perm in list(permutations(range(4)))[1:6]:
        t2 = Table(None)
        t2.__dict__.update({k: v for k, v in t.__dict__.items()})
        f = lambda c: c - c % 4 + perm[c % 4]
        t2.holes = [[f(c) for c in h] for h in t.holes]
        t2.full_board = [f(c) for c in t.full_board]
        t2.board = [f(c) for c in t.board]
        t2.cache = {}
        assert np.array_equal(base, encode_obs(t2, pid)), "suit canonicalisation failed"
    print("  observation: no hidden-card leakage, suit-invariant, global state = obs + others")


def test_bots():
    nrng = np.random.default_rng(0)
    for name in BOT_NAMES:
        for t in _mid_hand_tables(100, seed=13):
            assert t.mask()[bot_action(name, t, nrng)]
    print("  bots: always choose legal actions")


def _tiny(out, critic, extra=()):
    return ["--seed", "1", "--critic", critic, "--out", str(out), "--quiet",
            "--total-hands", "192", "--n-tables", "8", "--hands-per-table", "4", "--hidden", "32",
            "--snapshot-every", "2", "--eval-every-hands", "64", "--eval-deals", "16",
            "--final-eval-deals", "16", "--warmup-frac", "0.2", *extra]


def _log(path):
    with open(path, encoding="utf-8-sig") as f:
        return [{k: v for k, v in r.items() if k not in ("seconds", "hands_per_sec")} for r in csv.DictReader(f)]


def test_training_and_resume():
    from .train import main
    root = Path(tempfile.mkdtemp(prefix="ppo_selftest_"))
    try:
        for critic in ("local", "team", "global"):
            a, b = root / f"{critic}_full", root / f"{critic}_resumed"
            assert main(_tiny(a, critic)) == 0
            assert main(_tiny(b, critic, ["--stop-after-updates", "3"])) == 0
            assert not (b / "done.json").exists()
            assert main(_tiny(b, critic)) == 0  # resume
            pa = torch.load(a / "final_policies.pt", weights_only=False)["agents"]
            pb = torch.load(b / "final_policies.pt", weights_only=False)["agents"]
            for team in pa:
                for k in pa[team]:
                    assert torch.equal(pa[team][k], pb[team][k]), f"{critic}: {team}.{k} differs after resume"
            assert _log(a / "train_log.csv") == _log(b / "train_log.csv"), "train logs differ after resume"
            assert _log(a / "eval_log.csv") == _log(b / "eval_log.csv"), "eval logs differ after resume"
            assert main(_tiny(b, critic)) == 0  # already complete -> skip
            print(f"  training ({critic} critic): runs, and stop+resume == uninterrupted run")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    torch.set_num_threads(1)
    print("holdem_ppo self-test")
    test_engine_matches_reference()
    test_hand_category()
    test_observation()
    test_bots()
    test_training_and_resume()
    print("All tests passed.")


if __name__ == "__main__":
    main()
