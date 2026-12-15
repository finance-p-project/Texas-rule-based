"""Actor / critic networks, reward scaling and the PPO update."""
import math

import numpy as np
import torch
import torch.nn as nn

from .features import ACTOR_DIM, CRITIC_DIM, N_ACTIONS

# type -> (one shared network for the three members, reward, teammates' cards visible during play)
TYPES = {
    "A": dict(shared=False, reward="individual", share=False),
    "B": dict(shared=False, reward="individual", share=True),
    "C": dict(shared=True, reward="team", share=False),
    "D": dict(shared=True, reward="team", share=True),
    "E": dict(shared=False, reward="team", share=True),
    "F": dict(shared=False, reward="team", share=False),
}


def mlp(inp, out, hidden, out_gain):
    layers = [nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, out_gain if layer is layers[-1] else math.sqrt(2))
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Net(nn.Module):
    """One actor and one critic. A shared-policy team has one Net, the other types one per member."""

    def __init__(self, hidden, critic_dim=CRITIC_DIM):
        super().__init__()
        self.actor = mlp(ACTOR_DIM, N_ACTIONS, hidden, 0.01)
        self.critic = mlp(critic_dim, 1, hidden, 1.0)

    @staticmethod
    def masked_logits(logits, mask):
        return logits.masked_fill(~mask, -1e9)

    @torch.no_grad()
    def probs(self, obs, mask):
        return torch.softmax(self.masked_logits(self.actor(obs), mask), -1)

    @torch.no_grad()
    def value(self, critic_in):
        return self.critic(critic_in).squeeze(-1)


def make_nets(kind, hidden, critic_dim=CRITIC_DIM):
    return [Net(hidden, critic_dim) for _ in range(1 if TYPES[kind]["shared"] else 3)]


def sample(probs, rng):
    """Inverse-CDF sampling with a numpy Generator (all randomness stays in checkpointed RNGs)."""
    p = np.asarray(probs, dtype=np.float64)
    cdf = p.cumsum(1)
    u = (1.0 - rng.random(len(p)))[:, None] * cdf[:, -1:]  # in (0, total]: never picks a p=0 action
    return np.minimum((u > cdf).sum(1), N_ACTIONS - 1)


class RunningVar:
    """Running variance of terminal rewards, used to scale rewards (not shift them)."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if len(x) == 0:
            return
        bm, bv, bc = x.mean(), x.var(), len(x)
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    @property
    def scale(self):
        return 1.0 / math.sqrt(self.var + 1e-8)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def gae(values, reward, lam):
    """One player's decisions in one hand. gamma = 1, reward only after the last decision."""
    T = len(values)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nxt = values[t + 1] if t + 1 < T else 0.0
        r = reward if t == T - 1 else 0.0
        delta = r + nxt - values[t]
        last = delta + lam * last
        adv[t] = last
    return adv


def ppo_update(net, opt, batch, cfg, lr, ent_coef, gen):
    for g in opt.param_groups:
        g["lr"] = lr
    cin, mask = batch["cin"], batch["mask"]
    obs = cin[:, :ACTOR_DIM]
    act, old_logp, old_v = batch["act"], batch["logp"], batch["value"]
    adv_all, ret = batch["adv"], batch["ret"]
    n = len(act)
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
    mb_size = math.ceil(n / cfg["minibatches"])
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, mb_size):
            idx = perm[start:start + mb_size]
            if len(idx) < 2:  # a 1-sample remainder has no std for advantage normalisation
                continue
            logits = net.masked_logits(net.actor(obs[idx]), mask[idx])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[idx])
            entropy = dist.entropy().mean()
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()
            a = adv_all[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])).mean()
            v = net.critic(cin[idx]).squeeze(-1)
            vl = 0.5 * ((v - ret[idx]) ** 2).mean()
            loss = pg + cfg["vf_coef"] * vl - ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            # Actor and critic are separate networks: a large critic gradient must not shrink the actor's.
            nn.utils.clip_grad_norm_(net.actor.parameters(), cfg["max_grad_norm"])
            nn.utils.clip_grad_norm_(net.critic.parameters(), cfg["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                stats["policy_loss"].append(pg.item())
                stats["value_loss"].append(vl.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                stats["clipfrac"].append(((ratio - 1).abs() > cfg["clip"]).float().mean().item())
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    var_ret = ret.var().item()
    out["explained_var"] = float("nan") if var_ret == 0 else 1 - (ret - old_v).var().item() / var_ret
    return out
