"""Training and validation CLI. Main training waits for common engine approval."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
from holdem_common import VERSION, BOTS, new_deal, play_hand
from holdem_common.match import duplicate_match, league
from .model import Team, MODES, DIM

ENGINE_COMMIT = '5bd68f7836511b18dda26f8630dfd72d0eb4bb0f'
FORMAT = 'common-a2c-v1'


def atomic(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def tuples(value):
    return tuple(map(tuples, value)) if isinstance(value, list) else value


def engine_hash():
    import holdem_common.engine as engine
    return hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()


def engine_merged():
    return subprocess.run(['git', 'merge-base', '--is-ancestor', ENGINE_COMMIT, 'origin/main'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def reserve(root, amount, category):
    """Reserve BEFORE executing a batch: interrupted/replayed batches cannot hide budget.

    A crash can overcount up to one batch; reservations are never refunded/reduced.
    Separate provisional development ledger; no parallel training writers supported.
    """
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'budget_{category}.json'
    lock = root/f'.budget_{category}.lock'
    lock.mkdir()  # atomic exclusion, also detects an interrupted writer
    try:
        data = json.loads(path.read_text()) if path.exists() else {'reserved_hands': 0, 'batches': 0}
        if data['reserved_hands']+amount > 7_000_000:
            raise ValueError('Total reserved training budget exceeds 7 million')
        data['reserved_hands'] += amount
        data['batches'] += 1
        atomic(path, data)
    finally:
        lock.rmdir()


def train(root, mode, hands=1_000_000, provisional=False, resume=False,
          hidden=32, lr=.001, batch=128, refresh=1024, hours=12., allow_unmerged_engine=False):
    if mode not in MODES or not 0 < hands <= 1_000_000 or not 0 < hours <= 12:
        raise ValueError('Invalid mode, hand budget or time budget')
    if hidden < 1 or batch < 1 or refresh < batch or refresh % batch or not np.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid learning settings')
    if not provisional and (hands != 1_000_000 or not (allow_unmerged_engine or engine_merged())):
        raise ValueError('Official run requires merged pinned engine and 1 million target hands')
    root = Path(root)
    folder = root/('provisional' if provisional else 'official')/mode
    config = dict(mode=mode, hands=hands, seed=42, hidden=hidden, lr=lr, batch=batch,
                  refresh=refresh, hours=hours, provisional=provisional,
                  allow_unmerged_engine=allow_unmerged_engine,
                  engine_version=VERSION, engine_commit=ENGINE_COMMIT, engine_sha256=engine_hash(), dim=DIM)
    checkpoint = folder/'checkpoint.json'
    if resume:
        saved = json.loads(checkpoint.read_text())
        if saved['format'] != FORMAT or saved['run'] != config:
            raise ValueError('Resume settings/engine must exactly match')
        if saved['status'] != 'running':
            raise ValueError('Completed/time-limited run cannot be retrained')
        learner = Team.restore(saved['learner'])
        opponent = Team.restore(saved['opponent'])
        completed, next_refresh = saved['completed'], saved['next_refresh']
        started = saved['started_unix']
        rngs = [random.Random() for _ in range(3)]
        for rng, state in zip(rngs, saved['rngs']):
            rng.setstate(tuples(state))
    else:
        folder.mkdir(parents=True, exist_ok=False)
        learner = Team(mode, hidden=hidden)
        opponent = learner.frozen()
        completed, next_refresh = 0, refresh
        started = time.time()
        rngs = [random.Random(42), random.Random(1_000_000_042), random.Random(2_000_000_042)]
        atomic(folder/'initial.json', {'format': FORMAT, 'team': learner.export(), 'engine_sha256': engine_hash()})
        atomic(folder/'hardware.json', dict(platform=platform.platform(), processor=platform.processor(),
              cpu_count=os.cpu_count(), blas_threads=1, concurrent_runs=1,
              python=platform.python_version(), numpy=np.__version__,
              memory_bytes=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')))
    learner.training = True

    def save(status):
        atomic(checkpoint, dict(format=FORMAT, run=config, learner=learner.export(),
               opponent=opponent.export(), completed=completed, next_refresh=next_refresh,
               started_unix=started, elapsed_seconds=time.time()-started,
               rngs=[r.getstate() for r in rngs], status=status))

    save('running')
    while completed < hands and time.time()-started < hours*3600:
        if completed == next_refresh:
            opponent = learner.frozen()
            next_refresh += refresh
        count = min(batch, hands-completed, next_refresh-completed)
        reserve(root, count, 'provisional' if provisional else 'official')
        # Same-type frozen opponent, alternating left/right in each hand.
        actual, scores = 0, []
        for _ in range(count):
            if time.time()-started >= hours*3600:
                break
            side = completed % 2
            pols = (learner, opponent) if side == 0 else (opponent, learner)
            ars = (rngs[1], rngs[2]) if side == 0 else (rngs[2], rngs[1])
            result = play_hand(pols, new_deal(rngs[0]), ars)
            scores.append(sum(result['profit'][side*3:side*3+3]))
            completed += 1
            actual += 1
        metrics = learner.update(lr)
        row = dict(hand=completed, batch_hands=actual, elapsed_seconds=time.time()-started,
                   team_chips_mean=float(np.mean(scores)) if scores else None,
                   networks=metrics, opponent_snapshot_hand=next_refresh-refresh)
        save('running')
        with (folder/'training.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        if completed % (refresh*10) == 0 or completed == hands:
            print(f'{mode}: {completed}/{hands}, {time.time()-started:.1f}s', flush=True)
    status = 'completed' if completed == hands else 'time_limit'
    save(status)
    atomic(folder/'policy.json', dict(format=FORMAT, team=learner.export(), completed=completed,
           engine_version=VERSION, engine_sha256=engine_hash(), provisional=provisional))
    return learner.frozen(), completed


def load_policy(path):
    data = json.loads(Path(path).read_text())
    if data['format'] != FORMAT or data['engine_sha256'] != engine_hash():
        raise ValueError('Wrong policy format/engine source')
    return Team.restore(data['team'])


def evaluate(root, provisional=False, deals=10_000):
    """Common seed1000: all 15 pairs plus 18 bot matches. No updates."""
    if deals < 2 or (not provisional and deals != 10_000):
        raise ValueError('Official selection requires 10,000 duplicate deals')
    root = Path(root)
    folder = root/('provisional' if provisional else 'official')
    out = folder/'validation.json'
    if out.exists():
        raise FileExistsError('Keep previous validation results')
    teams = {m: load_policy(folder/m/'policy.json') for m in MODES}
    before = {m: t.export() for m, t in teams.items()}
    res = league(teams, n_deals=deals, seed=1000, timing=True)
    bots = {m: {b: duplicate_match(t, cls(), deals, 1000) for b, cls in BOTS.items()}
            for m, t in teams.items()}
    bot_mean = {m: sum(r['bb100'] for r in rows.values())/3 for m, rows in bots.items()}
    ranked = sorted(MODES, key=lambda m: (res['score'][m], bot_mean[m]), reverse=True)
    if {m:t.export() for m, t in teams.items()} != before:
        raise AssertionError('Evaluation mutated policy')
    data = dict(internal=res, bots=bots, bot_mean=bot_mean, selection_order=ranked,
                representative=ranked[0], provisional=provisional, seed=1000,
                evaluation_hands=2*deals*(15+18), tie_rule='internal mean then bot mean; exact remaining tie uses A..F')
    atomic(out, data)
    print(json.dumps({'ranking': ranked, 'scores': res['score'], 'act_ms': res['act_ms']}), flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=list(MODES))
    p.add_argument('--hands', type=int, default=1_000_000)
    p.add_argument('--provisional', action='store_true', help='Development only, not an official tournament run')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--allow-unmerged-engine', action='store_true',
                   help='Explicitly start using the pinned PR engine; records this decision in run config')
    p.add_argument('--deals', type=int, default=10_000)
    args = p.parse_args()
    if args.command == 'train':
        if args.mode is None:
            p.error('train requires --mode')
        train(args.root, args.mode, args.hands, args.provisional, args.resume,
              allow_unmerged_engine=args.allow_unmerged_engine)
    else:
        evaluate(args.root, args.provisional, args.deals)


if __name__ == '__main__':
    main()
