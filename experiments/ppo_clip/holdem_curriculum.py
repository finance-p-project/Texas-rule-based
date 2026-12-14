"""Two-stage offline Holdem curriculum: random opponents, then same-type self-play."""
import argparse
import copy
import csv
import json
import random
from pathlib import Path

from holdem_marl import BB, play_hand
from holdem_reinforce import DIM, Policy, RandomPolicy, encode, seats
from holdem_ppo import make_ppo_team, CLIP_RATIO, UPDATE_EPOCHS, MINIBATCH_SIZE
import numpy as np

# B has personal rewards AND teammate-card observations (unlike V3's B).
CONFIG = {
    'A': dict(shared_policy=False, team_reward=False, private=False),
    'B': dict(shared_policy=False, team_reward=False, private=True),
    'C': dict(shared_policy=True, team_reward=True, private=False),
    'D': dict(shared_policy=True, team_reward=True, private=True),
}


def make_team(mode, seed, hidden, algorithm='ppo'):
    if algorithm == 'ppo':
        return make_ppo_team('central' if CONFIG[mode]['shared_policy'] else 'individual', seed, hidden)
    if algorithm != 'reinforce':
        raise ValueError('Unknown algorithm')
    rng = np.random.default_rng(seed)
    return [Policy(rng, hidden) for _ in range(1 if CONFIG[mode]['shared_policy'] else 3)]


def play(left, right, mode_left, mode_right, deal_seed, action_seed, callback=None):
    def observe(pid, *args):
        mode = mode_left if pid < 3 else mode_right
        return encode(pid, *args, private=CONFIG[mode]['private'] if mode in CONFIG else False)
    return play_hand(seats(left) + seats(right), random.Random(deal_seed),
                     random.Random(action_seed), 0, 'public',
                     encode_observation=observe, on_result=callback)


def record(team, mode, history, profit):
    reward = sum(profit[:3]) / (3 * BB)
    for pid, policy in enumerate(seats(team)):
        policy.record(history[pid], reward if CONFIG[mode]['team_reward'] else profit[pid] / BB)


def snapshot(team):
    frozen = copy.deepcopy(team)
    for p in frozen:
        p.samples.clear()
    return frozen


def train(mode, seed, hands, warmup, hidden, batch, lr, refresh, algorithm, *, on_progress=None):
    """Carry the very same learner (including optimizer state) across both stages."""
    team = make_team(mode, seed, hidden, algorithm)
    initial = snapshot(team)
    if on_progress is not None:
        on_progress(team, initial, 0)
    deals = random.Random(seed)
    actions = random.Random(seed + 1_000_000_000)
    trace = []
    stages = [('random', warmup), ('selfplay', hands - warmup)]
    completed = 0
    warmup_team = None
    for phase, length in stages:
        opponent = [RandomPolicy() for _ in range(3)] if phase == 'random' else snapshot(team)
        for start in range(0, length, batch):
            # Relative to the stage boundary; never switch opponents within a batch.
            if phase == 'selfplay' and start % refresh == 0:
                opponent = snapshot(team)
            count = min(batch, length - start)
            scores = []
            def result(history, profit):
                record(team, mode, history, profit)
            for _ in range(count):
                b, _, _ = play(team, opponent, mode, 'random' if phase == 'random' else mode,
                               deals.getrandbits(64), actions.getrandbits(64), result)
                scores.append(-b)
            before = [p.copy() for net in team for p in net.params]
            for net in team:
                net.learn(count, lr)
                parameters = list(net.params) + list(getattr(net, 'value_params', []))
                if not all(np.isfinite(p).all() for p in parameters):
                    raise FloatingPointError(f'{mode}: nonfinite weights')
            change = sum(float(np.square(a-b).sum()) for a, b in
                         zip(before, [p for net in team for p in net.params])) ** .5
            trace.append(dict(hand=completed+start+count, phase=phase, batch_hands=count,
                              mean_team_chips=float(np.mean(scores)), parameter_change_l2=change,
                              opponent_snapshot_hand='' if phase == 'random' else completed+(start//refresh)*refresh))
            if on_progress is not None:
                on_progress(team, initial, completed+start+count)
        completed += length
        if phase == 'random':
            warmup_team = snapshot(team)
    return team, initial, warmup_team, trace


def evaluate(left, right, mode_left, mode_right, hands, seed):
    """Paired orientations: identical cards/seats; swap policies, independent action RNGs."""
    rng = random.Random(seed)
    paired = []
    raw = []
    for _ in range(hands):
        deal = rng.getrandbits(64)
        b1, _, _ = play(left, right, mode_left, mode_right, deal, rng.getrandbits(64))
        b2, _, _ = play(right, left, mode_right, mode_left, deal, rng.getrandbits(64))
        raw.extend((-b1, b2))
        paired.append((-b1+b2)/2)
    return dict(hands_per_orientation=hands, total_hands=2*hands,
                team_bb_per_100=float(np.mean(paired)/BB*100),
                paired_std_chips=float(np.std(paired, ddof=1)),
                positive_hand_fraction=float(np.mean(np.asarray(raw)>0)),
                tie_hand_fraction=float(np.mean(np.abs(raw)<1e-9)))


def save_policy(path, teams, seed, args):
    data = dict(format='holdem-curriculum-v1', seed=seed, treatments=CONFIG,
                algorithm=args.algorithm, opponent='random then latest frozen same-type snapshot',
                warmup_hands=args.warmup, selfplay_hands=args.train-args.warmup,
                ppo_settings=dict(clip_ratio=CLIP_RATIO, update_epochs=UPDATE_EPOCHS, minibatch_size=MINIBATCH_SIZE) if args.algorithm == 'ppo' else None,
                hidden=args.hidden, dim=DIM, training_hands_per_type=args.train,
                batch_size=args.batch_size, learning_rate=args.lr,
                snapshot_interval=args.snapshot_interval,
                teams={m: [p.export() for p in t] for m, t in teams.items()})
    path.write_text(json.dumps(data, allow_nan=False), encoding='utf8')


def load_policy(path):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if data.get('format') != 'holdem-curriculum-v1' or data.get('treatments') != CONFIG or data.get('dim') != DIM:
        raise ValueError('Not a compatible curriculum policy')
    teams = {}
    for mode in CONFIG:
        team = make_team(mode, 0, data['hidden'], 'reinforce')  # Actor-only inference; no critic required.
        saved = data['teams'][mode]
        if len(saved) != len(team):
            raise ValueError('Wrong policy count')
        for net, params in zip(team, saved):
            for dest, name in zip(net.params, ('w1', 'b1', 'w2', 'b2')):
                value = np.asarray(params[name], dtype=np.float32)
                if value.shape != dest.shape or not np.isfinite(value).all():
                    raise ValueError('Invalid policy weights')
                dest[:] = value
        teams[mode] = team
    return teams


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if (not 0 <= args.warmup < args.train or args.eval < 2 or not 1 <= args.hidden <= 256 or
            args.batch_size < 1 or args.snapshot_interval < args.batch_size or
            args.snapshot_interval % args.batch_size or not np.isfinite(args.lr) or
            args.lr <= 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.eval_seed < 0):
        raise ValueError('Invalid settings: require 0 <= warmup < train; snapshot interval must be a batch multiple')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'settings.json').write_text(json.dumps(dict(
        **{k:v for k,v in vars(args).items() if k != 'out'}, treatments=CONFIG), indent=2), encoding='utf8')
    matches, diagnostics = [], []
    for seed in args.seeds:
        teams = {}
        for mode in CONFIG:
            team, initial, warmup_team, trace = train(mode, seed, args.train, args.warmup, args.hidden,
                                                      args.batch_size, args.lr, args.snapshot_interval, args.algorithm)
            teams[mode] = team
            write_csv(args.out/f'train_{seed}_{mode}.csv', trace)
            for label, opponent, opponent_mode in (
                    ('initial_same_type', initial, mode),
                    ('random', [RandomPolicy() for _ in range(3)], 'random'),
                    ('common_initial_A', make_team('A', seed, args.hidden, args.algorithm), 'A')):
                for stage, candidate in (('before', initial), ('after_warmup', warmup_team), ('after', team)):
                    stats = evaluate(candidate, opponent, mode, opponent_mode, args.eval, args.eval_seed)
                    diagnostics.append(dict(seed=seed, model=mode, stage=stage, opponent=label, **stats))
            print(f'seed={seed} {mode}: {args.train} hands, {len(trace)} updates', flush=True)
        save_policy(args.out/f'policy_{seed}.json', teams, seed, args)
        # Evaluate reloaded weights, not only live objects.
        teams = load_policy(args.out/f'policy_{seed}.json')
        for i, a in enumerate(CONFIG):
            for b in list(CONFIG)[i:]:
                stats = evaluate(teams[a], teams[b], a, b, args.eval, args.eval_seed)
                matches.append(dict(seed=seed, row=a, column=b, **stats))
                if a != b:
                    matches.append(dict(seed=seed, row=b, column=a, **{
                        **stats, 'team_bb_per_100': -stats['team_bb_per_100'],
                        'positive_hand_fraction': 1-stats['positive_hand_fraction']-stats['tie_hand_fraction']}))
    write_csv(args.out/'matches.csv', matches)
    write_csv(args.out/'diagnostics.csv', diagnostics)
    aggregate = []
    for a in CONFIG:
        for b in CONFIG:
            values = [r['team_bb_per_100'] for r in matches if r['row']==a and r['column']==b]
            aggregate.append(dict(row=a, column=b, training_seeds=len(values),
                                  mean_team_bb_per_100=float(np.mean(values)),
                                  std_across_training_seeds=float(np.std(values, ddof=1)) if len(values)>1 else None))
    write_csv(args.out/'matrix_summary.csv', aggregate)
    print(f'Saved: {args.out}', flush=True)
    return matches, diagnostics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=int, default=100000, help='Total hands per type, including warmup')
    parser.add_argument('--warmup', type=int, default=20000, help='Random-opponent hands per type')
    parser.add_argument('--algorithm', choices=('ppo', 'reinforce'), default='ppo')
    parser.add_argument('--eval', type=int, default=5000, help='Paired deals per orientation')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--eval-seed', type=int, default=2_000_000_000)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--snapshot-interval', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--out', type=Path, default=Path('curriculum_results/run1'))
    run(parser.parse_args())
