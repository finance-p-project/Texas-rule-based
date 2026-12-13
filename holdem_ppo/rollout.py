"""Run many tables in lockstep: batch every pending decision through its controller's network.

A table has two sides: pids 0-2 and pids 3-5. Each side is driven by a controller:
  NetController - a team actor (learning or frozen),
  BotController - a fixed rule-based bot.
Learning controllers also collect per-seat trajectories for PPO.
"""
from collections import defaultdict

import numpy as np
import torch

from holdem_marl import BB
from .bots import bot_action
from .engine import Table
from .features import OBS_DIM, CRITICS, encode_obs
from .ppo import sample


class NetController:
    def __init__(self, agent, name, reward="individual", learn=False, critic="local"):
        self.agent, self.name, self.reward = agent, name, reward
        self.learn = learn
        self.critic_dim, self.critic_enc, _ = CRITICS[critic]
        self.episodes = []  # learning only: (steps, raw_reward, table_kind)

    def decide(self, tables, idxs, rng):
        n = len(idxs)
        obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        mask = np.zeros((n, 3), dtype=bool)
        cin = (np.zeros((n, self.critic_dim), dtype=np.float32)
               if self.learn and self.critic_enc is not None else None)
        for row, i in enumerate(idxs):
            t = tables[i]
            if cin is not None:
                self.critic_enc(t, t.to_act, cin[row])
                obs[row] = cin[row, :OBS_DIM]
            else:
                encode_obs(t, t.to_act, obs[row])
            mask[row] = t.mask()
        obs_t, mask_t = torch.from_numpy(obs), torch.from_numpy(mask)
        probs = self.agent.probs(obs_t, mask_t)
        actions = sample(probs, rng)
        if not self.learn:
            return actions, None
        cin_t = obs_t if cin is None else torch.from_numpy(cin)
        values = self.agent.value(cin_t).numpy()
        logp = np.log(probs.numpy()[np.arange(n), actions] + 1e-12)
        steps = [{"obs": obs[r], "cin": None if cin is None else cin[r], "mask": mask[r],
                  "act": int(actions[r]), "logp": float(logp[r]), "value": float(values[r])} for r in range(n)]
        return actions, steps


class BotController:
    learn = False

    def __init__(self, bot):
        self.bot, self.name = bot, f"bot:{bot}"

    def decide(self, tables, idxs, rng):
        return np.array([bot_action(self.bot, tables[i], rng) for i in idxs]), None


def team_reward(table, pid, kind):
    if kind == "individual":
        return table.profit[pid] / BB
    side = range(3) if pid < 3 else range(3, 6)
    return sum(table.profit[p] for p in side) / (3 * BB)


def play(tables, lineups, hands_per_table, rng, kinds=None):
    """Play hands_per_table complete hands on every table.

    lineups[i] = (controller for pids 0-2, controller for pids 3-5).
    kinds[i]  = label stored with learning episodes (e.g. 'current', 'snapshot', 'bot').
    Returns a list of (table index, hand number, profit list) for every finished hand,
    and per-controller 5-kind action counts.
    """
    n = len(tables)
    left = [hands_per_table] * n
    hand_no = [0] * n
    traj = [defaultdict(list) for _ in range(n)]
    results = []
    kind_counts = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    for t in tables:
        t.new_hand()
    live = list(range(n))
    while live:
        groups = {}
        for i in live:
            ctrl = lineups[i][tables[i].to_act >= 3]
            groups.setdefault(id(ctrl), (ctrl, []))[1].append(i)
        finished = []
        for ctrl, idxs in groups.values():
            actions, steps = ctrl.decide(tables, idxs, rng)
            for row, i in enumerate(idxs):
                t = tables[i]
                pid = t.to_act
                if steps is not None:
                    traj[i][pid].append(steps[row])
                done = t.step(int(actions[row]))
                kind_counts[ctrl.name][t.last_kind] += 1
                if done:
                    results.append((i, hand_no[i], t.profit))
                    for p, s in traj[i].items():
                        c = lineups[i][p >= 3]
                        c.episodes.append((s, team_reward(t, p, c.reward), kinds[i] if kinds else ""))
                    traj[i].clear()
                    hand_no[i] += 1
                    left[i] -= 1
                    if left[i]:
                        t.new_hand()
                    else:
                        finished.append(i)
        if finished:
            gone = set(finished)
            live = [i for i in live if i not in gone]
    return results, kind_counts


def duplicate_match(ctrl_x, ctrl_y, deals, n_tables, deal_seed, rng_seed):
    """X vs Y on identical deals, then with the sides swapped. Returns X's profit per deal (chips),
    averaged over the two orientations."""
    import random
    per_table = -(-deals // n_tables)
    totals = {}
    for flip in (False, True):
        tables = [Table(random.Random(deal_seed * 100_003 + i)) for i in range(n_tables)]
        lineups = [(ctrl_y, ctrl_x) if flip else (ctrl_x, ctrl_y)] * n_tables
        rng = np.random.default_rng([rng_seed, int(flip)])
        results, _ = play(tables, lineups, per_table, rng)
        for i, h, profit in results:
            x = sum(profit[3:]) if flip else sum(profit[:3])
            totals[(i, h)] = totals.get((i, h), 0.0) + x / 2
    return np.array([totals[k] for k in sorted(totals)][:deals])


def bb100(per_hand_chips):
    v = np.asarray(per_hand_chips, dtype=np.float64)
    m = v.mean() / BB * 100
    se = v.std(ddof=1) / np.sqrt(len(v)) / BB * 100 if len(v) > 1 else float("nan")
    return float(m), float(1.96 * se)
