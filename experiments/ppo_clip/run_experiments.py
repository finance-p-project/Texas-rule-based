"""PPO-Clip: base self-play, then two equal-budget continuation experiments.

Run with --stage base to stop after the shared base; --stage all continues both
branches. All evaluation policies are frozen. No real money or external data.
"""
import argparse
import csv
import json
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import holdem_curriculum as common
from holdem_marl import BB
from holdem_reinforce import DIM
from holdem_ppo import CLIP_RATIO, UPDATE_EPOCHS, MINIBATCH_SIZE
from run_ppo import (MODES, SOURCE_COMMIT, PPO_COMMIT, fixed_opponents,
                     observed_evaluation, parameter_change, read_csv)
import numpy as np

PHASES = ('base', 'extra_self', 'extra_mix')
STATE_FIELDS = ('params', 'm', 'v', 'value_params', 'value_first', 'value_second')


def csv_write(path, rows):
    if not rows:
        raise ValueError(f'Empty table: {path}')
    # A stable union of keys supports rows with different optional metrics.
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def save_checkpoint(path, teams, seed, hidden):
    """Persist Actor, Critic, Adam moment arrays, step and minibatch RNG state."""
    meta = dict(format='ppo-checkpoint-v1', seed=seed, hidden=hidden, modes=common.CONFIG)
    arrays = {}
    for mode, team in teams.items():
        for slot, net in enumerate(team):
            if net.samples:
                raise ValueError('Checkpoint only at a completed update boundary')
            prefix = f'{mode}_{slot}'
            meta[prefix] = dict(t=net.t, shuffle=net.shuffle.bit_generator.state)
            for field in STATE_FIELDS:
                for index, array in enumerate(getattr(net, field)):
                    arrays[f'{prefix}_{field}_{index}'] = array
    arrays['metadata'] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def load_checkpoint(path, seed, hidden):
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(saved['metadata'].item())
        if (meta['format'] != 'ppo-checkpoint-v1' or meta['seed'] != seed
                or meta['hidden'] != hidden or meta['modes'] != common.CONFIG):
            raise ValueError(f'Incompatible checkpoint {path}')
        teams = {mode: common.make_team(mode, seed, hidden, 'ppo') for mode in MODES}
        for mode, team in teams.items():
            for slot, net in enumerate(team):
                prefix = f'{mode}_{slot}'
                net.t = int(meta[prefix]['t'])
                net.shuffle.bit_generator.state = meta[prefix]['shuffle']
                for field in STATE_FIELDS:
                    for index, dest in enumerate(getattr(net, field)):
                        source = saved[f'{prefix}_{field}_{index}']
                        if source.shape != dest.shape or source.dtype.kind != "f" or not np.isfinite(source).all():
                            raise ValueError(f'Invalid state {prefix}_{field}_{index}')
                        getattr(net, field)[index] = source.copy()
    return teams


def freeze_actor(team, mode, hidden):
    """Inference-only copy; no learner, no Adam updates or shared parameter arrays."""
    fixed = common.make_team(mode, 0, hidden, 'reinforce')
    for original, clone in zip(team, fixed):
        for src, dest in zip(original.params, clone.params):
            dest[:] = src
            dest.flags.writeable = False
    return fixed


def write_policy(path, teams, seed, args, phase):
    self_extra = args.extra if phase == 'extra_self' else 0
    mix_extra = args.extra if phase == 'extra_mix' else 0
    json_write(path, dict(
        format='holdem-curriculum-v1', seed=seed, hidden=args.hidden, dim=DIM,
        treatments=common.CONFIG, algorithm='ppo', experiment=phase,
        base_selfplay_hands=args.base, extra_selfplay_hands=self_extra,
        extra_mixed_hands=mix_extra, training_hands_per_type=args.base+self_extra+mix_extra,
        teams={mode: [net.export() for net in team] for mode, team in teams.items()},
    ))


def shuffled_pool_schedule(hands, seed):
    """Every block of 4 has one A/B/C/D opponent, in a randomized order."""
    if hands % 4:
        raise ValueError('Mixed opponent hands must be divisible by 4')
    rng = random.Random(f'ppo-extra-pool:{seed}')
    for _ in range(hands // 4):
        modes = list(MODES)
        rng.shuffle(modes)
        yield from modes


def train_extra(team, mode, frozen_pool, seed, args, phase, progress):
    """Starting team is an independent reload of the same base checkpoint."""
    # The two branches use identical card and action seed streams per hand.
    # A separate RNG shuffles the opponent pool without affecting those streams.
    deals = random.Random(f'ppo-extra-deal:{seed}')
    actions = random.Random(f'ppo-extra-action:{seed}')
    schedule = iter(shuffled_pool_schedule(args.extra, seed))
    trace = []
    progress(team, args.base)
    for start in range(0, args.extra, args.batch_size):
        count = min(args.batch_size, args.extra-start)
        opponents = Counter()
        scores = []

        def result(history, profit):
            common.record(team, mode, history, profit)

        for _ in range(count):
            opponent_mode = mode if phase == 'extra_self' else next(schedule)
            opponent = frozen_pool[opponent_mode]
            opponents[opponent_mode] += 1
            b, _, _ = common.play(team, opponent, mode, opponent_mode,
                                  deals.getrandbits(64), actions.getrandbits(64), result)
            scores.append(-b)
        before = [p.copy() for net in team for p in net.params]
        for net in team:
            net.learn(count, args.lr)
            if not all(np.isfinite(p).all() for p in net.params + net.value_params):
                raise FloatingPointError(f'{mode}: non-finite parameters')
        trace.append(dict(
            hand=args.base+start+count, phase=phase, batch_hands=count,
            mean_team_chips=float(np.mean(scores)),
            parameter_change_l2=parameter_change(before, [p for net in team for p in net.params]),
            opponent_snapshot_hand=args.base,
            **{f'opponent_{m}_hands': opponents[m] for m in MODES},
        ))
        progress(team, args.base+start+count)
    return trace


def model_state_path(root, phase, seed):
    return root / phase / f'seed_{seed}' / 'checkpoint.npz'


def train_seed(root, phase, seed, args, directory):
    teams, summaries, curves, fixed_probe_rows, opponent_rows = {}, [], [], [], []
    pool = None
    if phase != 'base':
        teams = load_checkpoint(model_state_path(root, 'base', seed), seed, args.hidden)
        pool = {mode: freeze_actor(team, mode, args.hidden) for mode, team in teams.items()}
    finish = args.base if phase == 'base' else args.base + args.extra
    start_hand = 0 if phase == 'base' else args.base
    for mode in MODES:
        initial = common.make_team(mode, seed, args.hidden, 'ppo')
        start_team = initial if phase == 'base' else common.snapshot(teams[mode])
        started = time.perf_counter()
        curve_seconds = 0.
        next_curve = start_hand + args.curve_interval
        next_print = start_hand
        fixed_probes = []
        if phase != 'base':
            with np.load(root/'base'/f'seed_{seed}'/f'probes_{mode}.npz', allow_pickle=False) as f:
                fixed_probes = list(zip(f['slots'], f['observations'], f['masks']))

        def progress(team, hand):
            nonlocal curve_seconds, next_curve, next_print
            if hand >= next_print or hand == finish:
                print(f'[{phase}] Seed {seed} | {mode} | {hand:,}/{finish:,} '
                      f'cumulative hands | {time.perf_counter()-started:.1f}s', flush=True)
                while next_print <= hand:
                    next_print += args.progress_interval
            if hand not in (start_hand, finish) and hand < next_curve:
                return
            mark = time.perf_counter()
            for label, opponent, opponent_mode in fixed_opponents(initial, mode):
                if phase == 'base' and hand == 0 and label == 'initial_same_type':
                    stats, _ = observed_evaluation(team, opponent, mode, opponent_mode,
                                                   args.curve_eval, args.curve_seed, fixed_probes)
                else:
                    stats = common.evaluate(team, opponent, mode, opponent_mode,
                                            args.curve_eval, args.curve_seed)
                curves.append(dict(seed=seed, model=mode, stage=phase, hand=hand,
                                   opponent=label, **stats))
            while next_curve <= hand:
                next_curve += args.curve_interval
            curve_seconds += time.perf_counter()-mark

        if phase == 'base':
            team, _, _, trace = common.train(mode, seed, args.base, 0, args.hidden,
                                             args.batch_size, args.lr, args.snapshot_interval,
                                             'ppo', on_progress=lambda learner, _, hand: progress(learner, hand))
            teams[mode] = team
            np.savez_compressed(directory/f'probes_{mode}.npz',
                                slots=np.array([x[0] for x in fixed_probes], dtype=int),
                                observations=np.stack([x[1] for x in fixed_probes]),
                                masks=np.stack([x[2] for x in fixed_probes]))
            totals = {m: args.base if m == mode else 0 for m in MODES}
        else:
            team = teams[mode]
            trace = train_extra(team, mode, pool, seed, args, phase, progress)
            totals = {m: sum(row[f'opponent_{m}_hands'] for row in trace) for m in MODES}
        for m in MODES:
            opponent_rows.append(dict(seed=seed, model=mode, stage=phase, opponent=m,
                                      training_hands=totals[m]))
        csv_write(directory/f'train_{mode}.csv', trace)
        for probe, (slot, x, mask) in enumerate(fixed_probes):
            _, probabilities = teams[mode][slot].forward(x, mask)
            _, start_probabilities = start_team[slot].forward(x, mask)
            fixed_probe_rows.append(dict(seed=seed, model=mode, stage=phase,
                                         probe=probe, policy_slot=int(slot), street=int(np.argmax(x[104:108])),
                                         start_fold_prob=float(start_probabilities[0]),
                                         start_check_call_prob=float(start_probabilities[1]),
                                         start_raise_prob=float(start_probabilities[2]),
                                         fold_prob=float(probabilities[0]), check_call_prob=float(probabilities[1]),
                                         raise_prob=float(probabilities[2])))
        summaries.append(dict(
            seed=seed, model=mode, stage=phase, stage_training_hands=finish-start_hand,
            cumulative_training_hands=finish, batch_updates=len(trace),
            actor_optimizer_steps_added=sum(net.t for net in team)-sum(net.t for net in start_team),
            actor_optimizer_steps_total=sum(net.t for net in team),
            actor_parameters=sum(p.size for net in team for p in net.params),
            critic_parameters=sum(p.size for net in team for p in net.value_params),
            actor_change_l2=parameter_change([p for net in start_team for p in net.params],
                                             [p for net in team for p in net.params]),
            critic_change_l2=parameter_change([p for net in start_team for p in net.value_params],
                                              [p for net in team for p in net.value_params]),
            training_seconds=time.perf_counter()-started-curve_seconds,
            intermediate_eval_seconds=curve_seconds,
        ))
    # The two branches are always started from the original saved base, never each other.
    save_checkpoint(directory/'checkpoint.npz', teams, seed, args.hidden)
    write_policy(directory/'policy.json', teams, seed, args, phase)
    restored = common.load_policy(directory/'policy.json')
    for mode in MODES:
        for trained, actor in zip(teams[mode], restored[mode]):
            if not all(np.array_equal(a,b) for a,b in zip(trained.params, actor.params)):
                raise AssertionError('Actor save/load mismatch')
    for name, rows in [('training_summary', summaries), ('learning_curves', curves),
                       ('fixed_probes', fixed_probe_rows), ('opponent_counts', opponent_rows)]:
        csv_write(directory/f'{name}.csv', rows)


def evaluate_seed(root, phase, seed, reference_seed, args, directory):
    folder = root/phase/f'seed_{seed}'
    teams = common.load_policy(folder/'policy.json')
    # The reference is unchanged across stages, and comes from an independent
    # training seed whenever possible. One-seed smoke tests use a seen base pool.
    references = common.load_policy(root/'base'/f'seed_{reference_seed}'/'policy.json')
    matches, refs, behavior = [], [], []
    start = time.perf_counter()
    for i, left in enumerate(MODES):
        for right in MODES[i:]:
            stats = common.evaluate(teams[left], teams[right], left, right, args.eval, args.eval_seed)
            matches.append(dict(seed=seed, stage=phase, row=left, column=right, **stats))
            if left != right:
                matches.append(dict(seed=seed, stage=phase, row=right, column=left, **{
                    **stats, 'team_bb_per_100': -stats['team_bb_per_100'],
                    'positive_hand_fraction': 1-stats['positive_hand_fraction']-stats['tie_hand_fraction'],
                }))
    for mode in MODES:
        for opponent in MODES:
            stats, measured = observed_evaluation(teams[mode], references[opponent], mode, opponent,
                                                   args.reference_eval, args.reference_seed)
            labels = dict(seed=seed, stage=phase, model=mode, reference_model=opponent,
                          reference_training_seed=reference_seed,
                          reference_seen_in_extra_training=(seed == reference_seed))
            refs.append(dict(**labels, **stats))
            behavior.extend(dict(**labels, **row) for row in measured)
    csv_write(directory/'matches.csv', matches)
    csv_write(directory/'reference_scores.csv', refs)
    csv_write(directory/'behavior.csv', behavior)
    json_write(directory/'evaluation_time.json', dict(seconds=time.perf_counter()-start))
    print(f'[{phase}] Seed {seed} evaluation completed ({time.perf_counter()-start:.1f}s)', flush=True)


def mean_sd(values):
    return dict(mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values)>1 else '',
                n=len(values))


def summarize_phase(root, phase, seeds):
    path = root/phase
    for name in ('training_summary', 'learning_curves', 'fixed_probes', 'opponent_counts',
                 'matches', 'reference_scores', 'behavior'):
        eval_table = name in ('matches', 'reference_scores', 'behavior')
        tables = [path/f'seed_{seed}'/f'{name}.csv' for seed in seeds]
        if eval_table:
            tables = [p.parent/'evaluation'/p.name for p in tables]
        csv_write(path/f'{name}.csv', [row for table in tables for row in read_csv(table)])
    scores = {(int(row['seed']), row['row'], row['column']): float(row['team_bb_per_100'])
              for row in read_csv(path/'matches.csv')}
    by_seed, matrix, ranking = [], [], []
    for seed in seeds:
        for mode in MODES:
            by_seed.append(dict(seed=seed, model=mode,
                                mean_bb_per_100=float(np.mean([scores[seed, mode, m] for m in MODES if m!=mode]))))
    for left in MODES:
        for right in MODES:
            summary = mean_sd([scores[seed,left,right] for seed in seeds])
            matrix.append(dict(row=left, column=right, training_seeds=summary['n'],
                               mean_team_bb_per_100=summary['mean'], std_across_training_seeds=summary['sd']))
    for mode in MODES:
        summary = mean_sd([r['mean_bb_per_100'] for r in by_seed if r['model']==mode])
        ranking.append(dict(model=mode, mean_bb_per_100=summary['mean'],
                            std_across_training_seeds=summary['sd'], training_seeds=summary['n']))
    ranking.sort(key=lambda r: -r['mean_bb_per_100'])
    ranked = [dict(rank=1+sum(o['mean_bb_per_100']>r['mean_bb_per_100']+1e-10 for o in ranking), **r)
              for r in ranking]
    csv_write(path/'rankings.csv', ranked)
    csv_write(path/'rankings_by_seed.csv', by_seed)
    csv_write(path/'matrix_summary.csv', matrix)
    reference = read_csv(path/'reference_scores.csv')
    per_seed = []
    for seed in seeds:
        for mode in MODES:
            values = [float(r['team_bb_per_100']) for r in reference
                      if int(r['seed']) == seed and r['model'] == mode]
            if len(values) != 4:
                raise ValueError('Missing reference opponents')
            per_seed.append(dict(seed=seed, model=mode, stage=phase, reference_bb_per_100=float(np.mean(values))))
    csv_write(path/'reference_by_seed.csv', per_seed)
    print(f'[{phase}] ranking: '+ ' | '.join(
        f"{r['rank']}. {r['model']} {r['mean_bb_per_100']:+.2f}" for r in ranked), flush=True)


def summarize_all(root, phases, seeds):
    raw = [r for phase in phases for r in read_csv(root/phase/'reference_by_seed.csv')]
    lookup = {(r['stage'], int(r['seed']), r['model']):float(r['reference_bb_per_100']) for r in raw}
    reference_summary = []
    for phase in phases:
        for mode in MODES:
            stats = mean_sd([lookup[phase,s,mode] for s in seeds])
            reference_summary.append(dict(stage=phase, model=mode, mean_bb_per_100=stats['mean'],
                                          sd_across_training_seeds=stats['sd'], training_seeds=stats['n']))
    csv_write(root/'reference_comparison.csv', reference_summary)
    csv_write(root/'reference_by_seed.csv', raw)
    csv_write(root/'rankings_all.csv', [dict(stage=phase, **r) for phase in phases
                                      for r in read_csv(root/phase/'rankings.csv')])
    if len(phases) == 3:
        pairs = [('extra_self','base','more_selfplay'), ('extra_mix','base','mixed_vs_base'),
                 ('extra_mix','extra_self','mixed_vs_equal_budget_selfplay')]
        by_seed, aggregate = [], []
        for newer, older, label in pairs:
            for mode in MODES:
                differences = [lookup[newer,s,mode]-lookup[older,s,mode] for s in seeds]
                for seed, difference in zip(seeds,differences):
                    by_seed.append(dict(comparison=label, model=mode, seed=seed, delta_bb_per_100=difference))
                stats = mean_sd(differences)
                aggregate.append(dict(comparison=label, model=mode, mean_delta_bb_per_100=stats['mean'],
                                      sd_of_paired_seed_deltas=stats['sd'], training_seeds=stats['n']))
        csv_write(root/'improvement_by_seed.csv', by_seed)
        csv_write(root/'improvement.csv', aggregate)


def run(args):
    if (args.base<1 or args.extra<4 or args.extra%4 or min(args.eval,args.reference_eval,args.curve_eval)<2
        or args.batch_size<1 or args.snapshot_interval<args.batch_size
        or args.snapshot_interval%args.batch_size or not np.isfinite(args.lr) or args.lr<=0
        or not 1<=args.hidden<=256 or min(args.curve_interval,args.progress_interval)<1
        or len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0
        or min(args.eval_seed,args.reference_seed,args.curve_seed)<0
        or len({args.eval_seed,args.reference_seed,args.curve_seed})!=3
        or any(s in {args.eval_seed,args.reference_seed,args.curve_seed} for s in args.seeds)):
        raise ValueError('Invalid settings (extra hands must be a multiple of 4)')
    settings = {k:v for k,v in vars(args).items() if k not in ('out','stage')}
    settings.update(format='ppo-three-stage-v1', treatments=common.CONFIG,
                    source_commit=SOURCE_COMMIT, ppo_commit=PPO_COMMIT, algorithm='ppo-clip',
                    clip_ratio=CLIP_RATIO, update_epochs=UPDATE_EPOCHS, minibatch_size=MINIBATCH_SIZE,
                    extra_self_opponent='fixed same-type baseline snapshot throughout the additional stage',
                    extra_mix_opponent='four fixed baseline types, randomized balanced blocks of four',
                    reference_pool='next independent baseline training seed in requested seed order; same seed if only one')
    root = args.out
    root.mkdir(parents=True,exist_ok=True)
    settings_path = root/'settings.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding='utf8'))!=settings:
            raise ValueError('Different settings. Use a new --out folder, or repeat the original command.')
    else:
        if any(root.iterdir()):
            raise ValueError('Use an empty output folder for a new experiment')
        json_write(settings_path,settings)
    phases = PHASES if args.stage == 'all' else PHASES[:1]
    # Train all baseline seeds first to make cross-seed reference opponents available.
    started = time.perf_counter()
    for phase in phases:
        path = root/phase
        path.mkdir(exist_ok=True)
        for seed in args.seeds:
            target = path/f'seed_{seed}'
            if target.exists():
                print(f'[{phase}] Seed {seed} training already complete; skipping.',flush=True)
                continue
            working = Path(tempfile.mkdtemp(prefix=f'incomplete_{seed}_',dir=path))
            train_seed(root,phase,seed,args,working)
            working.rename(target)
        for i, seed in enumerate(args.seeds):
            folder = path/f'seed_{seed}'
            target = folder/'evaluation'
            if target.exists():
                print(f'[{phase}] Seed {seed} evaluation already complete; skipping.',flush=True)
                continue
            working = Path(tempfile.mkdtemp(prefix='incomplete_eval_',dir=folder))
            evaluate_seed(root,phase,seed,args.seeds[(i+1)%len(args.seeds)],args,working)
            working.rename(target)
        summarize_phase(root,phase,args.seeds)
    # Do not erase a completed three-phase summary if the user reruns --stage base.
    available = tuple(p for p in PHASES if (root/p/'reference_by_seed.csv').is_file())
    summarize_all(root,available,args.seeds)
    print(f'Results saved: {root.resolve()} | this invocation {time.perf_counter()-started:.1f}s',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=int,default=100000)
    p.add_argument('--extra',type=int,default=50000)
    p.add_argument('--stage',choices=('base','all'),default='all')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--eval',type=int,default=5000)
    p.add_argument('--reference-eval',type=int,default=1000)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--snapshot-interval',type=int,default=1024)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--curve-interval',type=int,default=20000)
    p.add_argument('--curve-eval',type=int,default=128)
    p.add_argument('--progress-interval',type=int,default=5000)
    p.add_argument('--eval-seed',type=int,default=2000000000)
    p.add_argument('--reference-seed',type=int,default=2500000000)
    p.add_argument('--curve-seed',type=int,default=3000000000)
    p.add_argument('--out',type=Path,default=Path('results/ppo_full'))
    return p


if __name__=='__main__':
    run(parser().parse_args())
