"""Reproducible fixed-opponent controls for virtual-chip research."""
from random import Random
from collections import OrderedDict
from math import log
import torch
from poker_env import DECK, RANKS, hand_rank
from tournament_observation import PUBLIC_DIM

WARMUP_WEIGHTS = {'random': .4, 'calling': .2, 'aggressive': .2, 'passive': .2}
BLIND_HISTORICAL_WEIGHTS = {'snapshot': .25, 'historical': .25, 'random': .15, 'calling': .15, 'aggressive': .10, 'passive': .10}


def warmup_kind(seed, episode, pool='initial'):
    if seed < 0 or episode < 0 or pool not in ('initial', 'diverse'):
        raise ValueError('Invalid warmup pool settings')
    if pool == 'initial':
        return 'snapshot'
    block, offset = divmod(episode, 10)
    order = ['random']*4 + ['calling']*2 + ['aggressive']*2 + ['passive']*2
    Random(f'warmup-pool-v1:{seed}:{block}').shuffle(order)
    return order[offset]


POOL_WEIGHTS = {'snapshot': .50, 'random': .15, 'calling': .15, 'heuristic': .20}
HISTORICAL_WEIGHTS = {'snapshot': .25, 'historical': .25, 'random': .15, 'calling': .15, 'heuristic': .20}
_BLOCK = ('snapshot',)*10 + ('random',)*3 + ('calling',)*3 + ('heuristic',)*4


def opponent_kind(seed, episode, pool='selfplay'):
    """Same schedule across modes; exactly the stated mix per complete block."""
    if seed < 0 or episode < 0 or pool not in ('selfplay', 'mixed', 'historical', 'historical-blind'):
        raise ValueError('Invalid opponent pool settings')
    if pool == 'selfplay':
        return 'snapshot'
    block, offset = divmod(episode, len(_BLOCK))
    order = list(_BLOCK)
    Random(f'opponent-pool-v1:{seed}:{block}').shuffle(order)
    if pool in ('historical', 'historical-blind'):
        slots = [i for i, kind in enumerate(order) if kind == 'snapshot']
        Random(f'historical-slots-v1:{seed}:{block}').shuffle(slots)
        for i in slots[:5]:
            order[i] = 'historical'
    if pool == 'historical-blind':
        slots = [i for i, kind in enumerate(order) if kind == 'heuristic']
        Random(f'blind-slots-v1:{seed}:{block}').shuffle(slots)
        for i, slot in enumerate(slots):
            order[slot] = 'aggressive' if i < 2 else 'passive'
    return order[offset]


class HistoricalPool:
    """Bounded FIFO of already frozen snapshots, excluding the current opponent."""
    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError('History capacity must be positive')
        self.capacity = capacity
        self.models = OrderedDict()

    def add(self, version, model):
        if version < 0 or version in self.models:
            raise ValueError('Invalid or repeated historical version')
        self.models[version] = model
        while len(self.models) > self.capacity:
            self.models.popitem(last=False)

    def choose(self, seed, episode, current_version):
        versions = [v for v in self.models if v < current_version]
        if not versions:
            return None
        version = Random(f'historical-model-v1:{seed}:{episode}').choice(versions)
        return version, self.models[version]



class FixedBot:
    """Fixed controls with own-card/public information only, no learning."""
    mode = 'A'

    def __init__(self, kind):
        if kind not in ('random', 'calling', 'heuristic', 'aggressive', 'passive'):
            raise ValueError('Unknown fixed bot')
        self.kind = kind

    def choose(self, obs, generator=None):
        legal = [i for i, a in enumerate(obs.actions) if a is not None]
        if not legal:
            raise ValueError('No legal action')
        if self.kind == 'random':
            i = legal[int(torch.randint(len(legal), (1,), generator=generator).item())]
            return i, -log(len(legal)), 0.0
        if self.kind == 'calling':
            if 1 not in legal:
                raise ValueError('Check/call unavailable')
            return 1, 0.0, 0.0
        if self.kind in ('aggressive', 'passive'):
            # Weight action families, not the number of available raise slots.
            weights = (0.1, 0.2, 0.7) if self.kind == 'aggressive' else (0.5, 0.45, 0.05)
            groups = [[i for i in legal if i == 0], [i for i in legal if i == 1], [i for i in legal if i >= 2]]
            active = [(g,w) for g,w in zip(groups,weights) if g]
            probs = torch.tensor([w for g,w in active], dtype=torch.float64)
            j = int(torch.multinomial(probs, 1, generator=generator).item())
            g,w = active[j]
            i = g[int(torch.randint(len(g), (1,), generator=generator).item())]
            return i, log(w/sum(v for _,v in active)/len(g)), 0.0
        # Deliberately simple, fixed strength categories, not an optimal policy.
        hole = [c for c, x in zip(DECK, obs.local[PUBLIC_DIM:PUBLIC_DIM+52]) if x > .5]
        board = [c for c, x in zip(DECK, obs.local[4:56]) if x > .5]
        if len(hole) != 2 or len(board) not in (0, 3, 4, 5):
            raise ValueError('Malformed card features')
        if not board:
            a, b = sorted((RANKS.index(c[0])+2 for c in hole), reverse=True)
            strength = 2 if (a == b and a >= 10) or (a == 14 and b >= 12) else 1 if a == b or (a >= 11 and b >= 10) else 0
        else:
            category = hand_rank(hole+board)[0]
            strength = 2 if category >= 2 else 1 if category == 1 else 0
        if strength == 2:
            i = next((j for j in (4, 3, 2, 1) if j in legal), legal[0])
        elif strength == 0 and 0 in legal:
            i = 0
        else:
            i = 1 if 1 in legal else legal[0]
        return i, 0.0, 0.0
