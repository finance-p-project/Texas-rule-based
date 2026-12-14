"""Checks for the MAPPO adapter of the common engine.

    python -m holdem_mappo.selftest
"""
import csv
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from holdem_common import BOTS, Deal, Hand, new_deal
from holdem_common.match import duplicate_match
from . import train
from .features import ACTOR_DIM, CARD_BLOCK, CRITIC_DIM, O_MATES, encode_actor, encode_critic
from .policy import MappoTeam
from .ppo import TYPES, Net, make_nets
from .rollout import BotController, NetController, play

TINY = ["--n-tables", "16", "--hands-per-table", "4", "--hidden", "32", "--minibatches", "4",
        "--snapshot-every", "2", "--eval-every-hands", "128", "--eval-deals", "16", "--final-eval-deals", "32",
        "--quiet"]


def _swap(holes, a, b):
    h = list(holes)
    h[a], h[b] = h[b], h[a]
    return h


def test_features():
    rng = random.Random(5)
    checked = 0
    for _ in range(300):
        deal = new_deal(rng)
        for share in (False, True):
            steps = rng.randrange(12)

            def at(holes):
                hand = Hand(Deal(holes, deal.board, deal.order), share=(share, share))
                r = random.Random(steps)
                for _ in range(steps):
                    if hand.done:
                        return None
                    hand.step(r.choice([a for a in range(4) if hand.legal()[a]]))
                if hand.done:
                    return None
                obs = hand.observe()
                return (obs["player"], encode_actor(obs, np.zeros(ACTOR_DIM, dtype=np.float32)),
                        encode_critic(obs, hand.all_holes(), np.zeros(CRITIC_DIM, dtype=np.float32)))
            base = at(deal.holes)
            if base is None:
                continue
            p, actor, critic = base
            assert np.isfinite(critic).all() and np.array_equal(critic[:ACTOR_DIM], actor)
            assert actor.min() >= 0 and actor.max() <= 1.0 + 1e-6
            mates = [q for q in range(6) if q != p and q // 3 == p // 3]
            opps = [q for q in range(6) if q // 3 != p // 3]
            # Same action sequence must stay legal after a swap: hole cards never affect legality.
            _, actor_o, critic_o = at(_swap(deal.holes, opps[0], opps[1]))
            _, actor_m, critic_m = at(_swap(deal.holes, mates[0], mates[1]))
            assert np.array_equal(actor, actor_o)            # opponents' cards never reach an actor
            assert not np.array_equal(critic, critic_o)      # the critic does see them
            if share:
                assert not np.array_equal(actor, actor_m) and actor[O_MATES:].sum() > 0
            else:
                assert np.array_equal(actor, actor_m) and not actor[O_MATES:].any()
            assert not np.array_equal(critic, critic_m)
            checked += 1
    assert checked > 300
    assert ACTOR_DIM == O_MATES + 2 * CARD_BLOCK and CRITIC_DIM == ACTOR_DIM + 5 * CARD_BLOCK
    return f"features: no opponent cards in the actor input, teammates' cards only when sharing ({checked} states)"


def test_types_and_budget():
    torch.manual_seed(0)
    for kind, t in TYPES.items():
        nets = make_nets(kind, 32)
        assert len(nets) == (1 if t["shared"] else 3)
        me = NetController(nets, kind, "me", learn=True)
        bot = BotController("random", 1)
        rngs = [random.Random(i) for i in range(6)]
        lineups = [(me, me), (me, bot), (bot, me)] * 2
        results = play(rngs, lineups, 5, np.random.default_rng(0), ["current", "bot", "bot"] * 2)
        assert len(results) == 30 and all(abs(sum(pr)) < 1e-9 for _, _, pr in results)
        n_steps = 0
        for k, eps in enumerate(me.episodes):
            for steps, reward, _ in eps:
                n_steps += len(steps)
                for x, mask, act, logp, value in steps:
                    assert x.shape == (CRITIC_DIM,) and mask[act] and logp <= 0
                    assert bool(x[O_MATES:ACTOR_DIM].any()) == t["share"]
        assert n_steps == me.counts.sum() > 0
        assert all(me.episodes) and (len(me.episodes) == 3) != t["shared"]
    # Rewards: individual = own profit, team = team mean, both in big blinds.
    from .rollout import reward_of
    profit = [4.0, -2.0, 1.0, -6.0, 5.0, -2.0]
    assert reward_of(profit, 1, "individual") == -1.0 and reward_of(profit, 1, "team") == 0.5
    assert reward_of(profit, 4, "team") == -0.5
    return "types A-F: network count, card sharing and rewards; every hand includes the learning team"


def test_training_and_resume(tmp):
    for kind in TYPES:
        a, b = tmp / f"{kind}_full", tmp / f"{kind}_resumed"
        args = ["--type", kind, "--total-hands", "256", *TINY]
        assert train.main([*args, "--out", str(a)]) == 0
        assert train.main([*args, "--out", str(b), "--stop-after-updates", "2"]) == 0
        assert not (b / "done.json").exists()
        assert train.main([*args, "--out", str(b)]) == 0
        pa, pb = (torch.load(d / "final_policy.pt", weights_only=False) for d in (a, b))
        assert len(pa["actors"]) == (1 if TYPES[kind]["shared"] else 3)
        for sa, sb in zip(pa["actors"], pb["actors"]):
            assert all(torch.equal(sa[k], sb[k]) for k in sa)
        for name in ("train_log.csv", "eval_log.csv"):
            ra, rb = (list(csv.DictReader((d / name).open(encoding="utf-8-sig"))) for d in (a, b))
            skip = {"seconds", "hands_per_sec"}
            assert [{k: v for k, v in r.items() if k not in skip} for r in ra] == \
                   [{k: v for k, v in r.items() if k not in skip} for r in rb], (kind, name)
            # 256 hands at 64 per update: four updates, evaluated after the second and at the end
            assert [r["update"] for r in ra] == (["1", "2", "3", "4"] if name == "train_log.csv" else ["2", "4"])
    return "training runs for all six types; stop + resume equals an uninterrupted run exactly"


def test_policy(tmp):
    for kind in ("B", "C"):
        path = tmp / f"{kind}_full" / "final_policy.pt"
        team = MappoTeam(path)
        assert team.share == TYPES[kind]["share"] and team.kind == kind
        saved = torch.load(path, weights_only=False)
        nets = []
        for sd in saved["actors"]:
            net = Net(saved["hidden"], critic_dim=1)
            net.actor.load_state_dict(sd)
            nets.append(net)
        rng = random.Random(3)
        seen = set()
        for _ in range(40):
            hand = Hand(new_deal(rng), share=(team.share, team.share))
            team.begin_hand()
            while not hand.done:
                obs = hand.observe()
                x = torch.from_numpy(encode_actor(obs, np.zeros(ACTOR_DIM, dtype=np.float32)))[None]
                net = nets[0 if team.shared else obs["member"]]
                want = net.probs(x, torch.tensor([obs["legal"]]))[0].numpy()
                got = team.probs(obs)
                assert np.abs(got - want).max() < 1e-5 and all(got[a] == 0 for a in range(4) if not obs["legal"][a])
                seen.add(obs["member"])
                a = team.act(obs, obs["legal"], rng)
                assert obs["legal"][a]
                hand.step(a)
        assert seen == {0, 1, 2}
        r1 = duplicate_match(MappoTeam(path), BOTS["tight"](), 30, 1000)
        r2 = duplicate_match(MappoTeam(path), BOTS["tight"](), 30, 1000)
        assert r1 == r2
    return "entry policy matches the trained network and plays reproducibly in the common engine"


def main():
    tmp = Path(tempfile.mkdtemp(prefix="holdem_mappo_test_"))
    try:
        for t in (test_features, test_types_and_budget):
            print("ok  ", t())
        for t in (test_training_and_resume, test_policy):
            print("ok  ", t(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
