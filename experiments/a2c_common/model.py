"""NumPy n-step A2C. Actor/Critic only see the declared observation."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_name] = '1'
import copy
import numpy as np

DIM = 316
MODES = {
    'A': (False, False, False), 'B': (False, False, True),
    'C': (True, True, False), 'D': (True, True, True),
    'E': (False, True, True), 'F': (False, True, False),
}  # shared networks, team reward, teammate cards


def encode(obs, share):
    """316 floats: cards108 + table8 + six relative seats16 + teammate cards104.

    Public history is summarized by each player's last action, not an RNN/full history.
    Absolute team/seat IDs are not fed in. Member chooses the network separately.
    """
    x = np.zeros(DIM, np.float32)
    x[list(obs['hole'])] = 1
    x[52 + np.asarray(obs['board'], dtype=int)] = 1
    x[104 + obs['street']] = 1
    order = list(obs['order'])
    pos = order.index(obs['player'])
    relative = order[pos:] + order[:pos]
    aggressor = obs['last_aggressor']
    x[108:116] = [obs['pot']/600, obs['bet']/100, obs['to_call']/100,
                  obs['raise_cost']/600, obs['last_raise']/100,
                  len(obs['history'])/100, pos/5,
                  -1 if aggressor is None else relative.index(aggressor)/5]
    last = {p: a for p, _, a, _ in obs['history']}
    for j, p in enumerate(relative):
        k = 116 + j*16
        x[k:k+6] = [obs['stack'][p]/100, obs['street_bet'][p]/100,
                     obs['total_bet'][p]/100, obs['folded'][p], obs['all_in'][p],
                     p//3 == obs['team']]
        x[k+6+order.index(p)] = 1
        if p in last:
            x[k+12+last[p]] = 1
    if share:
        mates = obs['mate_holes']
        if mates is None or set(mates) != set(obs['teammates']):
            raise ValueError('Sharing type requires exactly its two teammates')
        # Stable relative member order even after seat/team swaps.
        members = sorted(obs['teammates'], key=lambda p: (p % 3-obs['member']) % 3)
        for j, p in enumerate(members):
            x[212 + j*52 + np.asarray(mates[p], dtype=int)] = 1
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite observation')
    return x


def targets(values, reward, n=5, gamma=1.):
    """Each player's own decision trajectory; reward only on its final transition."""
    v = np.asarray(values)
    if n < 1 or not 0 <= gamma <= 1:
        raise ValueError('Bad n-step settings')
    return np.asarray([gamma**(len(v)-i-1)*reward if i+n >= len(v)
                       else gamma**n*v[i+n] for i in range(len(v))], dtype=v.dtype)


def logit_gradient(p, actions, advantage, entropy):
    lp = np.log(np.maximum(p, 1e-30))
    h = -(p*lp).sum(1, keepdims=True)
    g = -p.copy()
    g[np.arange(len(actions)), actions] += 1
    return (g*advantage[:, None] - entropy*p*(lp+h))/len(actions)


def adam(params, grads, moments, variances, step, lr):
    if not all(np.isfinite(g).all() for g in grads):
        raise FloatingPointError('Nonfinite gradients')
    norm = np.sqrt(sum(float(np.square(g, dtype=np.float64).sum()) for g in grads))
    scale = min(1., 5/max(norm, 1e-8))
    for w, g, m, v in zip(params, grads, moments, variances):
        g = g*scale
        m[:] = .9*m + .1*g
        v[:] = .999*v + .001*g*g
        w += lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    if not all(np.isfinite(w).all() for w in params):
        raise FloatingPointError('Nonfinite weights')
    return float(norm)


class Network:
    def __init__(self, rng, hidden, outputs):
        self.params = [rng.normal(0, 1/np.sqrt(DIM), (DIM, hidden)).astype(np.float32),
                       np.zeros(hidden, np.float32), np.zeros((hidden, outputs), np.float32),
                       np.zeros(outputs, np.float32)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x):
        w, b, w2, b2 = self.params
        h = np.tanh(x@w+b)
        return h, h@w2+b2

    def grads(self, x, h, dz):
        dh = (dz@self.params[2].T)*(1-h*h)
        return [x.T@dh, dh.sum(0), h.T@dz, dz.sum(0)]

    def update(self, grads, lr):
        self.step += 1
        return adam(self.params, grads, self.m, self.v, self.step, lr)

    def export(self):
        return {key: [p.tolist() for p in getattr(self, key)] for key in ('params', 'm', 'v')} | {'step': self.step}

    def restore(self, state):
        for key in ('params', 'm', 'v'):
            for dest, src in zip(getattr(self, key), state[key], strict=True):
                src = np.asarray(src, np.float32)
                if src.shape != dest.shape or not np.isfinite(src).all():
                    raise ValueError('Invalid network state')
                dest[:] = src
        self.step = int(state['step'])


class Team:
    def __init__(self, mode, seed=42, hidden=32, n_steps=5, gamma=1., entropy=.01, value_coef=.5):
        self.mode = mode
        shared, self.team_reward, self.share = MODES[mode]
        self.config = dict(mode=mode, seed=seed, hidden=hidden, n_steps=n_steps,
                           gamma=gamma, entropy=entropy, value_coef=value_coef)
        ar = np.random.default_rng(seed)
        cr = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.actors = [Network(ar, hidden, 4) for _ in range(1 if shared else 3)]
        self.critics = [Network(cr, hidden, 1) for _ in self.actors]
        self.training = False
        self.samples = [[] for _ in self.actors]
        self.begin_hand()

    def slot(self, member):
        return 0 if len(self.actors) == 1 else member

    def probabilities(self, x, mask, member):
        h, z = self.actors[self.slot(member)].forward(x)
        z = np.where(mask, z, -np.inf)
        p = np.exp(z-z.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        return h, p

    def begin_hand(self):
        self.history = [[], [], []]

    def act(self, obs, legal, rng):
        x = encode(obs, self.share)
        mask = np.asarray(legal, bool)
        if mask.shape != (4,) or not mask.any():
            raise ValueError('Expected nonempty four-action mask')
        member = obs['member']
        _, p = self.probabilities(x, mask, member)
        action = rng.choices(range(4), weights=p.tolist(), k=1)[0]
        if self.training:
            self.history[member].append((x, mask, action))
        return action

    def end_hand(self, team, result):
        if not self.training:
            return
        profit = result['profit'][team*3:team*3+3]
        common = sum(profit)/6  # 3 players * BB=2
        for member, history in enumerate(self.history):
            if not history:
                continue
            slot = self.slot(member)
            x = np.stack([r[0] for r in history])
            _, v = self.critics[slot].forward(x)
            y = targets(v[:, 0], common if self.team_reward else profit[member]/2,
                        self.config['n_steps'], self.config['gamma'])
            # Never bootstrap from another player or another hand.
            self.samples[slot].extend((a, b, c, float(t)) for (a, b, c), t in zip(history, y))
        self.begin_hand()

    def update(self, lr):
        metrics = []
        for slot, samples in enumerate(self.samples):
            if not samples:
                continue
            x, mask, action, y = zip(*samples)
            x, mask, action, y = np.stack(x), np.stack(mask), np.asarray(action), np.asarray(y, np.float32)
            h, p = self.probabilities(x, mask, slot)
            vh, v = self.critics[slot].forward(x)
            advantage = y-v[:, 0]
            dz = logit_gradient(p, action, advantage, self.config['entropy'])
            dg = (-self.config['value_coef']*advantage/len(y))[:, None]
            ag = self.actors[slot].grads(x, h, dz)
            # grad() above is ascent, so target-minus-value for critic ascent.
            cg = self.critics[slot].grads(x, vh, -dg)
            an = self.actors[slot].update(ag, lr)
            cn = self.critics[slot].update(cg, lr)
            metrics.append(dict(transitions=len(y), entropy=float(-(p*np.log(np.maximum(p, 1e-30))).sum(1).mean()),
                                critic_half_mse=float(.5*np.square(advantage).mean()),
                                actor_grad_norm=an, critic_grad_norm=cn))
            samples.clear()
        return metrics

    def frozen(self):
        out = copy.deepcopy(self)
        out.training = False
        out.samples = [[] for _ in out.actors]
        out.begin_hand()
        return out

    def export(self):
        if any(self.samples) or any(self.history):
            raise ValueError('Save only at a completed batch boundary')
        return dict(config=self.config, actors=[n.export() for n in self.actors],
                    critics=[n.export() for n in self.critics])

    @classmethod
    def restore(cls, state):
        team = cls(**state['config'])
        for kind in ('actors', 'critics'):
            for net, saved in zip(getattr(team, kind), state[kind], strict=True):
                net.restore(saved)
        return team
