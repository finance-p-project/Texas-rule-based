"""Play many hands of the common engine in lockstep, batching decisions through the networks.

A table has two sides (players 0-2 and 3-5); each side is driven by a controller:
  NetController - a team of networks (learning or frozen),
  BotController - one of the common engine's fixed bots.
A learning controller also collects each player's decisions for PPO.
"""
import random
from collections import defaultdict

import numpy as np
import torch

from holdem_common import BB, BOTS, Hand, new_deal
from .features import ACTOR_DIM, CRITIC_DIM, N_ACTIONS, encode_actor, encode_critic
from .ppo import TYPES, sample


class NetController:
    def __init__(self, nets, kind, name, learn=False):
        self.nets, self.kind, self.name, self.learn = nets, kind, name, learn
        t = TYPES[kind]
        self.share, self.reward, self.shared = t["share"], t["reward"], t["shared"]
        self.episodes = [[] for _ in nets]  # learning only, per network: (steps, reward, table kind)
        self.counts = np.zeros(N_ACTIONS, dtype=np.int64)

    def net_of(self, player):
        return 0 if self.shared else player % 3

    def decide(self, hands, rng):
        n = len(hands)
        x = np.zeros((n, CRITIC_DIM if self.learn else ACTOR_DIM), dtype=np.float32)
        mask = np.zeros((n, N_ACTIONS), dtype=bool)
        which = np.zeros(n, dtype=np.int64)
        for r, h in enumerate(hands):
            obs = h.observe()
            if self.learn:
                encode_critic(obs, h.all_holes(), x[r], h.fcache)
            else:
                encode_actor(obs, x[r], h.fcache)
            mask[r] = obs["legal"]
            which[r] = self.net_of(obs["player"])
        xt, mt = torch.from_numpy(x), torch.from_numpy(mask)
        probs = np.zeros((n, N_ACTIONS), dtype=np.float32)
        values = np.zeros(n, dtype=np.float32)
        for k, net in enumerate(self.nets):
            rows = np.nonzero(which == k)[0]
            if len(rows) == 0:
                continue
            idx = torch.from_numpy(rows)
            probs[rows] = net.probs(xt[idx, :ACTOR_DIM], mt[idx]).numpy()
            if self.learn:
                values[rows] = net.value(xt[idx]).numpy()
        actions = sample(probs, rng)
        np.add.at(self.counts, actions, 1)
        if not self.learn:
            return actions, None
        logp = np.log(probs[np.arange(n), actions] + 1e-12)
        return actions, [(x[r], mask[r], int(actions[r]), float(logp[r]), float(values[r])) for r in range(n)]


class BotController:
    learn = share = False

    def __init__(self, bot, seed=0):
        self.bot, self.name = BOTS[bot](), f"bot:{bot}"
        self.rng = random.Random(seed)

    def decide(self, hands, rng):
        out = np.zeros(len(hands), dtype=np.int64)
        for r, h in enumerate(hands):
            obs = h.observe()
            out[r] = self.bot.act(obs, obs["legal"], self.rng)
        return out, None


def reward_of(profit, player, kind):
    if kind == "individual":
        return profit[player] / BB
    lo = 0 if player < 3 else 3
    return sum(profit[lo:lo + 3]) / (3 * BB)


def play(deal_rngs, lineups, hands_per_table, rng, kinds=None):
    """Play hands_per_table hands on every table.

    deal_rngs[i] = random.Random that deals table i.
    lineups[i]   = (controller of players 0-2, controller of players 3-5).
    kinds[i]     = label stored with learning episodes ('current', 'snapshot', 'bot').
    Returns [(table, hand number, profit of the six players)].
    """
    n = len(deal_rngs)

    def deal(i):
        h = Hand(new_deal(deal_rngs[i]), (lineups[i][0].share, lineups[i][1].share))
        h.fcache = {}
        return h

    hands = [deal(i) for i in range(n)]
    left = [hands_per_table] * n
    hand_no = [0] * n
    traj = [defaultdict(list) for _ in range(n)]
    results = []
    live = list(range(n))
    while live:
        groups = {}
        for i in live:
            ctrl = lineups[i][hands[i].to_act >= 3]
            groups.setdefault(id(ctrl), (ctrl, []))[1].append(i)
        finished = set()
        for ctrl, idxs in groups.values():
            actions, steps = ctrl.decide([hands[i] for i in idxs], rng)
            for row, i in enumerate(idxs):
                h = hands[i]
                if steps is not None:
                    traj[i][h.to_act].append(steps[row])
                if not h.step(int(actions[row])):
                    continue
                results.append((i, hand_no[i], h.profit))
                for p, s in traj[i].items():
                    c = lineups[i][p >= 3]
                    c.episodes[c.net_of(p)].append((s, reward_of(h.profit, p, c.reward), kinds[i] if kinds else ""))
                traj[i].clear()
                hand_no[i] += 1
                left[i] -= 1
                if left[i]:
                    hands[i] = deal(i)
                else:
                    finished.add(i)
        if finished:
            live = [i for i in live if i not in finished]
    return results


def duplicate_match(ctrl_x, ctrl_y, deals, n_tables, deal_seed, rng_seed):
    """X against Y on identical deals, then with the sides swapped.
    Returns X's team profit per deal in chips, averaged over the two orientations."""
    per_table = -(-deals // n_tables)
    totals = {}
    for flip in (False, True):
        deal_rngs = [random.Random(deal_seed * 100_003 + i) for i in range(n_tables)]
        lineups = [(ctrl_y, ctrl_x) if flip else (ctrl_x, ctrl_y)] * n_tables
        rng = np.random.default_rng([rng_seed, int(flip)])
        for i, h, profit in play(deal_rngs, lineups, per_table, rng):
            x = sum(profit[3:]) if flip else sum(profit[:3])
            totals[(i, h)] = totals.get((i, h), 0.0) + x / 2
    return np.array([totals[k] for k in sorted(totals)][:deals])


def bb100(per_deal_chips):
    v = np.asarray(per_deal_chips, dtype=np.float64)
    m = v.mean() / BB * 100
    se = v.std(ddof=1) / np.sqrt(len(v)) / BB * 100 if len(v) > 1 else float("nan")
    return float(m), float(1.96 * se)
