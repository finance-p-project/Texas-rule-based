"""Sequential A-F training then fixed protocol evaluation; preserves completed runs."""
import argparse
import json
import time
from pathlib import Path
from .run import train, evaluate, atomic, ENGINE_COMMIT, engine_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--allow-unmerged-engine', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=args.resume)
    manifest = args.root/'session.json'
    if not args.resume:
        atomic(manifest, dict(started_unix=time.time(), engine_commit=ENGINE_COMMIT,
               engine_sha256=engine_hash(), training_seed=42, validation_seed=1000,
               target_hands_per_type=1_000_000, max_hours_per_type=12,
               total_budget=7_000_000, sequential=True, status='running',
               device_note='Execution host recorded in hardware.json; not the user MacBook. Tournament laptop requirement not assumed satisfied.',
               allow_unmerged_engine=args.allow_unmerged_engine))
    state = json.loads(manifest.read_text())
    if state['engine_commit'] != ENGINE_COMMIT or state['engine_sha256'] != engine_hash():
        raise ValueError('Do not change the pinned engine during a run')
    try:
        for mode in 'ABCDEF':
            checkpoint = args.root/'official'/mode/'checkpoint.json'
            saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
            if saved and saved['status'] in ('completed', 'time_limit'):
                print(f'{mode}: retained {saved["completed"]} hands ({saved["status"]})', flush=True)
                continue
            state.update(current_type=mode, status='training')
            atomic(manifest, state)
            print(f'Start {mode}: seed42, 1000000 hands, CPU one thread', flush=True)
            train(args.root, mode, resume=bool(saved), allow_unmerged_engine=args.allow_unmerged_engine)
        state.update(status='evaluating', current_type=None)
        atomic(manifest, state)
        output = args.root/'official'/'validation.json'
        if not output.exists():
            evaluate(args.root)
        state.update(status='completed', finished_unix=time.time())
        atomic(manifest, state)
    except BaseException as error:
        state.update(status='interrupted', error=repr(error), interrupted_unix=time.time())
        atomic(manifest, state)
        raise


if __name__ == '__main__':
    main()
