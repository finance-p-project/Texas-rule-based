"""Tournament entry: a trained team as a policy of the common engine.

    from holdem_mappo.policy import MappoTeam
    team = MappoTeam("runs_nl/C_s42/final_policy.pt")      # team.share tells the engine what it may see

Only the actors are loaded. Inference is plain numpy on one thread; the critic is never used in play.
"""
import numpy as np
import torch

from .features import ACTOR_DIM, N_ACTIONS, encode_actor
from .ppo import TYPES


class MappoTeam:
    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.kind = d["type"]
        t = TYPES[self.kind]
        self.share, self.shared = t["share"], t["shared"]
        self.info = {k: d.get(k) for k in ("type", "engine_version", "trained_hands", "config")}
        # actor = Linear, Tanh, Linear, Tanh, Linear
        self.actors = [[(sd[f"{i}.weight"].numpy().astype(np.float64), sd[f"{i}.bias"].numpy().astype(np.float64))
                        for i in (0, 2, 4)] for sd in d["actors"]]
        self.cache = {}

    def begin_hand(self):
        self.cache = {}  # per-hand feature cache; nothing is carried between hands

    def probs(self, obs):
        h = encode_actor(obs, np.zeros(ACTOR_DIM), self.cache)
        layers = self.actors[0 if self.shared else obs["member"]]
        for w, b in layers[:-1]:
            h = np.tanh(w @ h + b)
        w, b = layers[-1]
        logits = w @ h + b
        logits[~np.asarray(obs["legal"], dtype=bool)] = -np.inf
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def act(self, obs, legal, rng):
        cdf = np.cumsum(self.probs(obs))
        u = (1.0 - rng.random()) * cdf[-1]  # in (0, total]: never picks a p=0 action
        return min(int((u > cdf).sum()), N_ACTIONS - 1)
