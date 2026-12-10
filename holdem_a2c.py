"""Synchronous n-step Advantage Actor-Critic for the existing fixed-limit engine."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from holdem_marl import BB, rank_hand
from holdem_reinforce import DIM, Policy, RandomPolicy, adam_ascent
from holdem_curriculum import CONFIG, play, record, snapshot, write_csv
from holdem_curriculum import evaluate as base_evaluate


def nstep_targets(values, reward, n_steps=5, gamma=1.):
    """One player's decision sequence. Only its last transition has terminal reward."""
    values = np.asarray(values)
    if n_steps < 1 or not 0 <= gamma <= 1:
        raise ValueError('Invalid horizon or discount')
    targets = np.empty_like(values)
    for i in range(len(values)):
        end = min(i+n_steps, len(values))
        targets[i] = (gamma**(len(values)-i-1)*reward if end == len(values)
                      else gamma**n_steps*values[end])
    return targets


def actor_logit_gradient(probabilities, actions, advantages, entropy_coef):
    logp = np.log(np.maximum(probabilities, 1e-30))
    entropy = -(probabilities*logp).sum(axis=1, keepdims=True)
    gradient = -probabilities.copy()
    gradient[np.arange(len(actions)), actions] += 1
    gradient *= advantages[:, None]
    gradient -= entropy_coef*probabilities*(logp+entropy)
    return gradient/len(actions)


class A2CPolicy(Policy):
    def __init__(self, actor_rng, critic_rng, hidden, n_steps=5, gamma=1.,
                 entropy_coef=.01, value_coef=.5):
        super().__init__(actor_rng, hidden)
        self.value_params = [critic_rng.normal(0, 1/np.sqrt(DIM), (DIM, hidden)).astype(np.float32),
                             np.zeros(hidden, np.float32), np.zeros(hidden, np.float32),
                             np.zeros(1, np.float32)]
        self.value_m = [np.zeros_like(p) for p in self.value_params]
        self.value_v = [np.zeros_like(p) for p in self.value_params]
        self.n_steps, self.gamma = n_steps, gamma
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.last_metrics = {}

    def value(self, features):
        w1, b1, w2, b2 = self.value_params
        hidden = np.tanh(features@w1+b1)
        return hidden, hidden@w2+b2

    def record(self, history, reward):
        if not history:
            return
        features = np.stack([state[0] for state, _ in history])
        _, values = self.value(features)
        targets = nstep_targets(values, reward, self.n_steps, self.gamma)
        # Compute each player's targets BEFORE pooling shared-policy experiences.
        self.samples.extend((state, action, float(target))
                            for (state, action), target in zip(history, targets))

    def gradients(self, x, masks, actions, targets):
        hidden, probabilities = self.forward(x, masks)
        vh, values = self.value(x)
        advantages = targets-values  # Detached in the actor derivative below.
        dz = actor_logit_gradient(probabilities, actions, advantages, self.entropy_coef)
        dh = (dz@self.params[2].T)*(1-hidden**2)
        actor_grads = [x.T@dh, dh.sum(0), hidden.T@dz, dz.sum(0)]
        error = self.value_coef*(targets-values)/len(targets)
        dvh = error[:, None]*self.value_params[2]*(1-vh**2)
        critic_grads = [x.T@dvh, dvh.sum(0), vh.T@error, np.array([error.sum()])]
        if not all(np.isfinite(g).all() for g in actor_grads+critic_grads):
            raise FloatingPointError('Nonfinite A2C gradients')
        entropy = -(probabilities*np.log(np.maximum(probabilities, 1e-30))).sum(1)
        metrics = dict(actor_loss=float(np.mean(-advantages*np.log(
            np.maximum(probabilities[np.arange(len(actions)), actions], 1e-30)))),
            critic_half_mse=float(.5*np.mean((targets-values)**2)),
            entropy=float(entropy.mean()), transitions=len(actions))
        return actor_grads, critic_grads, metrics

    def learn(self, hands, lr):
        if not self.samples:
            self.last_metrics = {}
            return
        states, actions, targets = zip(*self.samples)
        x = np.stack([state[0] for state in states])
        masks = np.stack([state[1] for state in states])
        actor_grads, critic_grads, self.last_metrics = self.gradients(
            x, masks, np.asarray(actions), np.asarray(targets, np.float32))
        self.t += 1
        # Exactly ONE optimizer update per fresh rollout, no PPO epochs/clipping.
        adam_ascent(self.params, actor_grads, self.m, self.v, self.t, lr)
        adam_ascent(self.value_params, critic_grads, self.value_m, self.value_v, self.t, lr)
        self.samples.clear()


def make_team(mode, seed, hidden, n_steps=5, gamma=1., entropy_coef=.01, value_coef=.5):
    actor_rng = np.random.default_rng(seed)
    critic_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    return [A2CPolicy(actor_rng, critic_rng, hidden, n_steps, gamma, entropy_coef, value_coef)
            for _ in range(1 if CONFIG[mode]['shared_policy'] else 3)]


class CallingPolicy:
    def action(self, state, legal, epsilon, rng):
        return 1  # Check/call is always a legal action in this engine.


def hand_group(x):
    own = np.flatnonzero(x[:52]).tolist()
    board = np.flatnonzero(x[52:104]).tolist()
    if not board:
        return 'pre_pair' if own[0]//4 == own[1]//4 else 'pre_nonpair'
    return 'made_'+str(rank_hand(own+board)[0])


class MeasuredPolicy:
    def __init__(self, policy, slot, metrics, probes=None):
        self.policy, self.slot, self.metrics, self.probes = policy, slot, metrics, probes

    def action(self, state, legal, epsilon, rng):
        x, mask = state
        _, p = self.policy.forward(x, mask)
        action = rng.choices(legal, weights=p[legal], k=1)[0]
        k = (int(np.argmax(x[104:108])), 'paid_call' if x[110] > 0 else 'free_check', hand_group(x))
        row = self.metrics[k]
        row['decisions'] += 1
        row['entropy_sum'] += float(-(p*np.log(np.maximum(p, 1e-30))).sum())
        for i, name in enumerate(('fold', 'check_call', 'raise')):
            row[name+'_count'] += int(action == i)
            row[name+'_legal'] += int(mask[i])
        if self.probes is not None and len(self.probes) < 256:
            self.probes.append((self.slot, x.copy(), mask.copy()))
        return action


def evaluate(left, right, mode_left, mode_right, hands, seed, probes=None):
    metrics = defaultdict(lambda: defaultdict(float))
    measured = [MeasuredPolicy(p, i, metrics, probes) for i, p in enumerate(left)]
    stats = base_evaluate(measured, right, mode_left, mode_right, hands, seed)
    rows = []
    for (street, cost, group), row in sorted(metrics.items()):
        rows.append(dict(street=street, call_cost=cost, hand_group=group, **row,
                         mean_entropy=row['entropy_sum']/row['decisions']))
    return stats, rows


def probe_entropy(team, probes):
    by_slot = defaultdict(list)
    for slot, x, mask in probes:
        by_slot[slot].append((x, mask))
    entropies = []
    for slot, data in by_slot.items():
        x = np.stack([s[0] for s in data]); masks = np.stack([s[1] for s in data])
        _, p = team[slot].forward(x, masks)
        entropies.extend(-(p*np.log(np.maximum(p, 1e-30))).sum(1))
    return float(np.mean(entropies)) if entropies else None


def train_type(mode, seed, args, root):
    team = make_team(mode, seed, args.hidden, args.n_steps, args.gamma,
                     args.entropy_coef, args.value_coef)
    initial = snapshot(team)
    randoms, callers = [RandomPolicy() for _ in range(3)], [CallingPolicy() for _ in range(3)]
    probes, curves, behavior, traces = [], [], [], []
    started = time.perf_counter()
    def measure(hand):
        for label, opponent, opp_mode in [('initial_same_type', initial, mode),
                                            ('random', randoms, 'random'), ('calling', callers, 'random')]:
            stats, actions = evaluate(team, opponent, mode, opp_mode, args.curve_eval,
                                      args.curve_seed, probes if hand == 0 and not probes else None)
            curves.append(dict(seed=seed, model=mode, hand=hand, opponent=label, **stats,
                               fixed_probe_entropy=probe_entropy(team, probes)))
            behavior.extend(dict(seed=seed, model=mode, hand=hand, opponent=label, **r) for r in actions)
        # Actor AND critic stored together; optimizer restart is not offered by this format.
        save_policy(root/f'checkpoint_{seed}_{mode}_{hand}.json', {mode: team}, seed, args)
        print(f'seed={seed} {mode} hand={hand}/{args.train} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    measure(0)
    decks, actions = random.Random(seed), random.Random(seed+1_000_000_000)
    completed, opponent, next_refresh = 0, None, args.warmup
    next_curve = args.curve_interval
    while completed < args.train:
        phase = 'random' if completed < args.warmup else 'selfplay'
        if phase == 'selfplay' and (opponent is None or completed >= next_refresh):
            opponent = snapshot(team)
            next_refresh = completed+args.snapshot_interval
        boundaries = [args.train, completed+args.batch_size]
        boundaries.append(args.warmup if phase == 'random' else next_refresh)
        end = min(boundaries); count = end-completed
        actor_before = [p.copy() for net in team for p in net.params]
        critic_before = [p.copy() for net in team for p in net.value_params]
        scores = []
        for _ in range(count):
            def result(history, profit):
                record(team, mode, history, profit)
            b, _, _ = play(team, randoms if phase == 'random' else opponent, mode,
                           'random' if phase == 'random' else mode,
                           decks.getrandbits(64), actions.getrandbits(64), result)
            scores.append(-b)
        for net in team:
            net.learn(count, args.lr)
            if not all(np.isfinite(p).all() for p in net.params+net.value_params):
                raise FloatingPointError('Nonfinite weights')
        def change(before, after):
            return float(np.sqrt(sum(float(np.square(a-b).sum()) for a,b in zip(before,after))))
        metrics = [net.last_metrics for net in team if net.last_metrics]
        traces.append(dict(seed=seed, model=mode, hand=end, phase=phase, batch_hands=count,
                           mean_team_chips=float(np.mean(scores)),
                           actor_change_l2=change(actor_before,[p for net in team for p in net.params]),
                           critic_change_l2=change(critic_before,[p for net in team for p in net.value_params]),
                           opponent_snapshot_hand='' if phase == 'random' else next_refresh-args.snapshot_interval,
                           **{k:float(np.mean([m[k] for m in metrics])) for k in ('actor_loss','critic_half_mse','entropy')}))
        completed = end
        if completed >= next_curve or completed == args.train or completed == args.warmup:
            measure(completed)
            write_csv(root/f'train_{seed}_{mode}.csv', traces)
            while next_curve <= completed:
                next_curve += args.curve_interval
    np.savez_compressed(root/f'probes_{seed}_{mode}.npz',
                        slots=np.array([p[0] for p in probes]),
                        observations=np.stack([p[1] for p in probes]), masks=np.stack([p[2] for p in probes]))
    return team, initial, curves, behavior


def save_policy(path, teams, seed, args):
    data = dict(format='holdem-a2c-v1', algorithm='n-step A2C', seed=seed, treatments=CONFIG,
                dim=DIM, hidden=args.hidden, training=dict(n_steps=args.n_steps, gamma=args.gamma,
                entropy_coef=args.entropy_coef, value_coef=args.value_coef, lr=args.lr,
                batch_size=args.batch_size, snapshot_interval=args.snapshot_interval,
                warmup=args.warmup, train=args.train),
                teams={mode:[dict(actor=p.export(),critic={k:v.tolist() for k,v in zip(
                    ('w1','b1','w2','b2'),p.value_params)}) for p in team] for mode,team in teams.items()})
    path.write_text(json.dumps(data, allow_nan=False), encoding='utf8')


def load_policy(path):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if data.get('format') != 'holdem-a2c-v1' or data.get('dim') != DIM or data.get('treatments') != CONFIG:
        raise ValueError('Incompatible A2C checkpoint')
    cfg=data['training']; teams={}
    for mode, saved in data['teams'].items():
        team = make_team(mode, 0, data['hidden'], cfg['n_steps'], cfg['gamma'], cfg['entropy_coef'], cfg['value_coef'])
        if len(team) != len(saved): raise ValueError('Wrong policy count')
        for net, weights in zip(team,saved):
            for name, params in [('actor', net.params), ('critic',net.value_params)]:
                for dest, key in zip(params, ('w1','b1','w2','b2')):
                    value = np.asarray(weights[name][key], np.float32)
                    if value.shape != dest.shape or not np.isfinite(value).all(): raise ValueError('Bad weights')
                    dest[:] = value
        teams[mode] = team
    return teams


def run(args):
    positive = [args.train,args.eval,args.hidden,args.batch_size,args.snapshot_interval,
                args.n_steps,args.curve_interval,args.curve_eval]
    if (min(positive)<1 or args.eval<2 or args.curve_eval<2 or args.hidden>256 or
            not 0<=args.warmup<args.train or not 0<=args.gamma<=1 or
            not np.isfinite([args.lr,args.entropy_coef,args.value_coef]).all() or args.lr<=0 or
            args.entropy_coef<0 or args.value_coef<=0 or min(args.seeds)<0 or
            min(args.eval_seed,args.curve_seed)<0 or len(set(args.seeds))!=len(args.seeds)):
        raise ValueError('Invalid settings')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'settings.json').write_text(json.dumps({**{k:v for k,v in vars(args).items() if k!='out'},
        'algorithm':'n-step A2C','treatments':CONFIG},indent=2),encoding='utf8')
    matches,diagnostics,curves,behavior=[],[],[],[]; started=time.perf_counter()
    for seed in args.seeds:
        teams, initials = {}, {}
        for mode in CONFIG:
            team,initial,c,b = train_type(mode,seed,args,args.out)
            teams[mode],initials[mode]=team,initial;curves+=c;behavior+=b
        save_policy(args.out/f'policy_{seed}.json',teams,seed,args)
        restored=load_policy(args.out/f'policy_{seed}.json')
        for mode in CONFIG:
            for label,opponent,opp_mode in [('initial_same_type',initials[mode],mode),
                ('random',[RandomPolicy() for _ in range(3)],'random'),('calling',[CallingPolicy() for _ in range(3)],'random')]:
                for stage,candidate in [('before',initials[mode]),('after',restored[mode])]:
                    stats,actions=evaluate(candidate,opponent,mode,opp_mode,args.eval,args.eval_seed)
                    diagnostics.append(dict(seed=seed,model=mode,stage=stage,opponent=label,**stats))
                    behavior+= [dict(seed=seed,model=mode,hand=stage,opponent=label,**r) for r in actions]
        for i,a in enumerate(CONFIG):
            for b in list(CONFIG)[i:]:
                stats=base_evaluate(restored[a],restored[b],a,b,args.eval,args.eval_seed)
                matches.append(dict(seed=seed,row=a,column=b,**stats))
                if a!=b: matches.append(dict(seed=seed,row=b,column=a,**{**stats,
                    'team_bb_per_100':-stats['team_bb_per_100'],
                    'positive_hand_fraction':1-stats['positive_hand_fraction']-stats['tie_hand_fraction']}))
    for name,rows in [('matches',matches),('diagnostics',diagnostics),('learning_curves',curves),('behavior',behavior)]:
        write_csv(args.out/f'{name}.csv',rows)
    aggregate=[]
    for a in CONFIG:
        for b in CONFIG:
            values=[r['team_bb_per_100'] for r in matches if r['row']==a and r['column']==b]
            aggregate.append(dict(row=a,column=b,training_seeds=len(values),
                mean_team_bb_per_100=float(np.mean(values)),
                std_across_training_seeds=float(np.std(values,ddof=1)) if len(values)>1 else None))
    write_csv(args.out/'matrix_summary.csv',aggregate)
    (args.out/'timing.json').write_text(json.dumps(dict(elapsed_seconds=time.perf_counter()-started)),encoding='utf8')
    print('Complete:',args.out,flush=True)
    return matches,diagnostics


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in [('train',100000),('warmup',0),('eval',5000),('hidden',32),('batch-size',128),
        ('snapshot-interval',1024),('n-steps',5),('curve-interval',20000),('curve-eval',256),
        ('eval-seed',2000000000),('curve-seed',3000000000)]:p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.001),('gamma',1.),('entropy-coef',.01),('value-coef',.5)]:p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--out',type=Path,default=Path('a2c_results/run1'))
    return p


if __name__=='__main__':run(parser().parse_args())
