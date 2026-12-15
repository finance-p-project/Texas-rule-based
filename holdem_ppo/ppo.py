"""Actor / critic networks, reward scaling and the PPO update (one team = one actor + one critic)."""
import math

import numpy as np
import torch
import torch.nn as nn


def mlp(inp, out, hidden, out_gain):
    layers = [nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, out_gain if layer is layers[-1] else math.sqrt(2))
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class TeamAgent(nn.Module):
    """Shared by the three seats of one team. critic_dim = OBS_DIM (IPPO) or GLOBAL_DIM (MAPPO)."""

    def __init__(self, obs_dim, critic_dim, hidden):
        super().__init__()
        self.actor = mlp(obs_dim, 3, hidden, 0.01)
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


def sample(probs, rng):
    """Inverse-CDF sampling with a numpy Generator (keeps all randomness in checkpointed RNGs)."""
    p = probs.numpy().astype(np.float64)
    cdf = p.cumsum(1)
    u = (1.0 - rng.random(len(p)))[:, None] * cdf[:, -1:]  # in (0, total]: never picks a p=0 action
    a = (u > cdf).sum(1)
    return np.minimum(a, 2)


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
    """One seat's trajectory in one hand. gamma = 1, reward only at the last decision."""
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


def ppo_update(agent, opt, batch, cfg, lr, ent_coef, gen):
    for g in opt.param_groups:
        g["lr"] = lr
    obs, cin, mask = batch["obs"], batch["cin"], batch["mask"]
    act, old_logp, old_v = batch["act"], batch["logp"], batch["value"]
    adv_all, ret = batch["adv"], batch["ret"]
    n = len(act)
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clipfrac": [],
             "actor_grad_norm": [], "critic_grad_norm": []}
    mb_size = math.ceil(n / cfg["minibatches"])
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, mb_size):
            idx = perm[start:start + mb_size]
            if len(idx) < 2:  # a 1-sample remainder has no std for advantage normalisation
                continue
            logits = agent.masked_logits(agent.actor(obs[idx]), mask[idx])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[idx])
            entropy = dist.entropy().mean()
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()
            a = adv_all[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])).mean()
            v = agent.critic(cin[idx]).squeeze(-1)
            if cfg["value_clip"] > 0:
                v_clip = old_v[idx] + (v - old_v[idx]).clamp(-cfg["value_clip"], cfg["value_clip"])
                vl = 0.5 * torch.max((v - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2).mean()
            else:
                vl = 0.5 * ((v - ret[idx]) ** 2).mean()
            loss = pg + cfg["vf_coef"] * vl - ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            if cfg["separate_grad_clip"]:
                # Actor and critic are separate networks: a large critic gradient must not shrink the actor's.
                ga = nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg["max_grad_norm"])
                gc = nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg["max_grad_norm"])
            else:
                ga = gc = nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
            opt.step()
            stats["actor_grad_norm"].append(float(ga))
            stats["critic_grad_norm"].append(float(gc))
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
