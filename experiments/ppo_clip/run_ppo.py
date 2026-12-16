"""Reproducible PPO-Clip self-play experiments and briefing tables for A/B/C/D."""

import argparse
import csv
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import holdem_curriculum as common
from holdem_marl import rank_hand
from holdem_ppo import CLIP_RATIO, UPDATE_EPOCHS, MINIBATCH_SIZE
import numpy as np


MODES = tuple(common.CONFIG)
ACTIONS = ('fold', 'check_call', 'raise')
SOURCE_COMMIT = '293a9afa9c283e17bac5c16deea3382031b9cb9b'
PPO_COMMIT = '5bc8949da001fc9308a55f65ae25fdfe622ce4ac'


class CallingPolicy:
    def action(self, state, legal, epsilon, rng):
        return 1  # Check/call is always legal.


def hand_group(x):
    own = np.flatnonzero(x[:52]).tolist()
    board = np.flatnonzero(x[52:104]).tolist()
    if not board:
        return 'pre_pair' if own[0] // 4 == own[1] // 4 else 'pre_nonpair'
    return 'made_' + str(rank_hand(own + board)[0])


class MeasuredPolicy:
    """Record only the acting player's permitted observation and legal choices."""

    def __init__(self, policy, slot, counts, probes):
        self.policy = policy
        self.slot = slot
        self.counts = counts
        self.probes = probes

    def action(self, state, legal, epsilon, rng):
        x, mask = state
        _, probabilities = self.policy.forward(x, mask)
        action = rng.choices(legal, weights=probabilities[legal], k=1)[0]
        seats = x[113:155].reshape(6, 7)[1:]
        teammate_raised = bool(np.any((seats[:, 1] > 0) & (seats[:, 6] > 0)))
        key = (int(np.argmax(x[104:108])), int(x[110] > 0),
               int(teammate_raised), hand_group(x))
        counts = self.counts[key]
        counts['decisions'] += 1
        for i, name in enumerate(ACTIONS):
            counts[name + '_count'] += int(action == i)
            counts[name + '_legal'] += int(mask[i])
        if self.probes is not None and len(self.probes) < 256:
            self.probes.append((self.slot, x.copy(), mask.copy()))
        return action


def observed_evaluation(team, opponent, mode, opponent_mode, hands, seed, probes=None):
    counts = defaultdict(lambda: defaultdict(int))
    measured = [MeasuredPolicy(net, i, counts, probes) for i, net in enumerate(team)]
    score = common.evaluate(measured, opponent, mode, opponent_mode, hands, seed)
    rows = []
    for (street, paid_call, team_raise, group), counts_row in sorted(counts.items()):
        rows.append(dict(street=street, paid_call=paid_call,
                         teammate_last_raise=team_raise, hand_group=group, **counts_row))
    return score, rows


def save_policy(path, teams, seed, args):
    # Preserve the common Actor-only inference schema; also keep Critic weights.
    temp = path.with_suffix('.tmp')
    common.save_policy(temp, teams, seed, args)
    data = json.loads(temp.read_text(encoding='utf8'))
    data['opponent'] = ('random then latest frozen same-type snapshot' if args.warmup
                        else 'latest frozen same-type snapshot')
    data['critic_weights'] = {
        mode: [{key: values.tolist() for key, values in zip(
            ('w1', 'b1', 'w2', 'b2'), net.value_params)} for net in team]
        for mode, team in teams.items()
    }
    temp.write_text(json.dumps(data, allow_nan=False), encoding='utf8')
    temp.replace(path)


def fixed_opponents(initial, mode):
    return (
        ('initial_same_type', initial, mode),
        ('random', [common.RandomPolicy() for _ in range(3)], 'random'),
        ('calling', [CallingPolicy() for _ in range(3)], 'random'),
    )


def parameter_change(before, after):
    return float(np.sqrt(sum(float(np.square(x - y).sum())
                             for x, y in zip(before, after))))


def train_seed(seed, args, directory):
    teams, initials, probes_by_mode = {}, {}, {}
    curves, training, behavior, probes_rows = [], [], [], []
    for mode in MODES:
        probes = []
        started = time.perf_counter()
        next_curve = args.curve_interval
        evaluation_seconds = 0.0

        def progress(team, initial, hand):
            nonlocal next_curve, evaluation_seconds
            if hand not in (0, args.train, args.warmup) and hand < next_curve:
                return
            checkpoint_started = time.perf_counter()
            for label, opponent, opponent_mode in fixed_opponents(initial, mode):
                if hand == 0 and label == 'initial_same_type':
                    stats, _ = observed_evaluation(team, opponent, mode, opponent_mode,
                                                   args.curve_eval, args.curve_seed, probes)
                else:
                    stats = common.evaluate(team, opponent, mode, opponent_mode,
                                            args.curve_eval, args.curve_seed)
                curves.append(dict(seed=seed, model=mode, hand=hand, opponent=label, **stats))
            evaluation_seconds += time.perf_counter() - checkpoint_started
            while next_curve <= hand:
                next_curve += args.curve_interval
            print(f'seed={seed} {mode} hand={hand:,}/{args.train:,} '
                  f'elapsed={time.perf_counter()-started:.1f}s', flush=True)

        team, initial, _, trace = common.train(
            mode, seed, args.train, args.warmup, args.hidden, args.batch_size,
            args.lr, args.snapshot_interval, 'ppo', on_progress=progress,
        )
        teams[mode], initials[mode], probes_by_mode[mode] = team, initial, probes
        common.write_csv(directory / f'train_{mode}.csv', trace)
        training.append(dict(
            seed=seed, model=mode, training_hands=args.train, batch_updates=len(trace),
            actor_optimizer_steps=sum(net.t for net in team),
            critic_optimizer_steps=sum(net.t for net in team),
            actor_parameters=sum(p.size for net in team for p in net.params),
            critic_parameters=sum(p.size for net in team for p in net.value_params),
            actor_change_l2=parameter_change([p for net in initial for p in net.params],
                                             [p for net in team for p in net.params]),
            critic_change_l2=parameter_change([p for net in initial for p in net.value_params],
                                              [p for net in team for p in net.value_params]),
            training_seconds=time.perf_counter() - started - evaluation_seconds,
            intermediate_eval_seconds=evaluation_seconds,
        ))
    # Use the reloaded (fixed) policies for final evaluation, as PR #5 does.
    policy_file = directory / 'policy.json'
    save_policy(policy_file, teams, seed, args)
    restored = common.load_policy(policy_file)
    for mode in MODES:
        for trained, loaded in zip(teams[mode], restored[mode]):
            if not all(np.array_equal(a, b) for a, b in zip(trained.params, loaded.params)):
                raise AssertionError('Actor weights changed during save/load')
        for index, (slot, x, mask) in enumerate(probes_by_mode[mode]):
            for stage, candidate in (('before', initials[mode]), ('after', restored[mode])):
                _, probabilities = candidate[slot].forward(x, mask)
                probes_rows.append(dict(seed=seed, model=mode, probe=index, stage=stage,
                                        policy_slot=slot, street=int(np.argmax(x[104:108])),
                                        **{name + '_prob': float(probabilities[i])
                                           for i, name in enumerate(ACTIONS)}))
        np.savez_compressed(directory / f'probes_{mode}.npz',
                            slots=np.array([p[0] for p in probes_by_mode[mode]]),
                            observations=np.stack([p[1] for p in probes_by_mode[mode]]),
                            masks=np.stack([p[2] for p in probes_by_mode[mode]]))

    diagnostics, matches = [], []
    print(f'seed={seed} final frozen evaluation', flush=True)
    for mode in MODES:
        for label, opponent, opponent_mode in fixed_opponents(initials[mode], mode):
            for stage, candidate in (('before', initials[mode]), ('after', restored[mode])):
                stats, actions = observed_evaluation(candidate, opponent, mode, opponent_mode,
                                                      args.eval, args.eval_seed)
                diagnostics.append(dict(seed=seed, model=mode, stage=stage, opponent=label, **stats))
                behavior.extend(dict(seed=seed, model=mode, stage=stage, opponent=label, **row)
                                for row in actions)
    for i, left in enumerate(MODES):
        for right in MODES[i:]:
            stats = common.evaluate(restored[left], restored[right], left, right,
                                    args.eval, args.eval_seed)
            matches.append(dict(seed=seed, row=left, column=right, **stats))
            if left != right:
                matches.append(dict(seed=seed, row=right, column=left, **{
                    **stats,
                    'team_bb_per_100': -stats['team_bb_per_100'],
                    'positive_hand_fraction': 1 - stats['positive_hand_fraction'] - stats['tie_hand_fraction'],
                }))
    for name, rows in (
            ('matches', matches), ('diagnostics', diagnostics), ('learning_curves', curves),
            ('behavior', behavior), ('fixed_probes', probes_rows), ('training_summary', training)):
        common.write_csv(directory / f'{name}.csv', rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def summarize(root, seeds):
    data = {}
    for name in ('matches', 'diagnostics', 'learning_curves', 'behavior', 'fixed_probes', 'training_summary'):
        rows = [row for seed in seeds for row in read_csv(root / f'seed_{seed}' / f'{name}.csv')]
        common.write_csv(root / f'{name}.csv', rows)
        data[name] = rows
    scores = {(int(row['seed']), row['row'], row['column']): float(row['team_bb_per_100'])
              for row in data['matches']}
    rank_by_seed, matrix = [], []
    for seed in seeds:
        values = {mode: float(np.mean([scores[seed, mode, opponent] for opponent in MODES
                                      if mode != opponent])) for mode in MODES}
        for mode, value in values.items():
            rank_by_seed.append(dict(seed=seed, model=mode, mean_bb_per_100=value))
    for left in MODES:
        for right in MODES:
            values = [scores[seed, left, right] for seed in seeds]
            matrix.append(dict(row=left, column=right, training_seeds=len(values),
                               mean_team_bb_per_100=float(np.mean(values)),
                               std_across_training_seeds=float(np.std(values, ddof=1)) if len(values) > 1 else ''))
    ranking = []
    for mode in MODES:
        values = [row['mean_bb_per_100'] for row in rank_by_seed if row['model'] == mode]
        ranking.append(dict(model=mode, mean_bb_per_100=float(np.mean(values)),
                            std_across_training_seeds=float(np.std(values, ddof=1)) if len(values) > 1 else '',
                            training_seeds=len(values)))
    ranking.sort(key=lambda row: -row['mean_bb_per_100'])
    # Equal weights across the three other modes and across independent training seeds.
    ranked = [
        dict(rank=1 + sum(other['mean_bb_per_100'] > row['mean_bb_per_100'] + 1e-10
                          for other in ranking), **row)
        for row in ranking
    ]
    common.write_csv(root / 'matrix_summary.csv', matrix)
    common.write_csv(root / 'rankings_by_seed.csv', rank_by_seed)
    common.write_csv(root / 'rankings.csv', ranked)
    print('Completed seeds:', ', '.join(map(str, seeds)), flush=True)
    for row in ranked:
        print(f"{row['rank']}. {row['model']}  {row['mean_bb_per_100']:+.2f} BB/100", flush=True)
    return ranked


def run(args):
    if (not 0 <= args.warmup < args.train or args.eval < 2 or args.curve_eval < 2
            or args.curve_interval < 1 or not 1 <= args.hidden <= 256
            or args.batch_size < 1 or args.snapshot_interval < args.batch_size
            or args.snapshot_interval % args.batch_size or not np.isfinite(args.lr)
            or args.lr <= 0 or min(args.seeds + [args.eval_seed, args.curve_seed]) < 0
            or len(set(args.seeds)) != len(args.seeds)):
        raise ValueError('Invalid training/evaluation settings')
    args.algorithm = 'ppo'
    settings = {key: value for key, value in vars(args).items() if key != 'out'}
    settings.update(treatments=common.CONFIG, source_commit=SOURCE_COMMIT, ppo_commit=PPO_COMMIT,
                    clip_ratio=CLIP_RATIO, update_epochs=UPDATE_EPOCHS, minibatch_size=MINIBATCH_SIZE,
                    format='ppo-selfplay-experiment-v1')
    args.out.mkdir(parents=True, exist_ok=True)
    settings_file = args.out / 'settings.json'
    if settings_file.exists():
        if json.loads(settings_file.read_text(encoding='utf8')) != settings:
            raise ValueError('Existing run has different settings; choose a new --out directory')
    else:
        if any(args.out.iterdir()):
            raise ValueError('Use an empty output directory for a new experiment')
        settings_file.write_text(json.dumps(settings, indent=2), encoding='utf8')
    started = time.perf_counter()
    completed = []
    for seed in args.seeds:
        target = args.out / f'seed_{seed}'
        if target.exists():
            print(f'Seed {seed} already complete; skipping', flush=True)
        else:
            # Rename only after all results have been written. A failed seed can be restarted.
            working = Path(tempfile.mkdtemp(prefix=f'incomplete_{seed}_', dir=args.out))
            train_seed(seed, args, working)
            working.rename(target)
        completed.append(seed)
        summarize(args.out, completed)
    (args.out / 'last_invocation_seconds.txt').write_text(
        f'{time.perf_counter()-started:.3f}\n', encoding='utf8')
    print(f'Results: {args.out.resolve()}', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=int, default=100000)
    p.add_argument('--warmup', type=int, default=0)
    p.add_argument('--eval', type=int, default=5000)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--snapshot-interval', type=int, default=1024)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--eval-seed', type=int, default=2000000000)
    p.add_argument('--curve-seed', type=int, default=3000000000)
    p.add_argument('--curve-interval', type=int, default=20000)
    p.add_argument('--curve-eval', type=int, default=256)
    p.add_argument('--out', type=Path, default=Path('results/ppo_full'))
    return p


if __name__ == '__main__':
    run(parser().parse_args())
