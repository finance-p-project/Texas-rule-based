"""Train several types (A-F) in parallel processes. Safe to re-run: finished runs are skipped and
unfinished ones resume from their last checkpoint.

    python -m holdem_mappo.run_all --types A B C D E F --workers 4

A run that exits with an error is resumed automatically (--retries times). On Windows each run gets
no console of its own, so closing the launcher's window cannot kill the runs; Ctrl+C in the launcher
still stops everything. Other options (e.g. --total-hands) are passed on to every run.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from .ppo import TYPES


def spawn(cmd, log, env):
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--types", nargs="+", choices=list(TYPES), default=list(TYPES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4, help="parallel processes (about 1.5 GB of memory each)")
    p.add_argument("--root", type=Path, default=Path("runs_nl"))
    p.add_argument("--retries", type=int, default=3, help="automatic resumes per run after an error exit")
    p.add_argument("--log", type=Path, help="append the launcher's own output to this file "
                   "(needed under pythonw.exe, which has no console)")
    args, extra = p.parse_known_args()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log, "a", encoding="utf8", buffering=1)
    env = dict(os.environ, HOLDEM_MAPPO_WORKERS=str(args.workers))  # recorded with each run's hardware info

    jobs = []
    for kind in args.types:
        out = args.root / f"{kind}_s{args.seed}"
        if (out / "done.json").exists():
            print(f"skip (done): {out}")
            continue
        jobs.append((out, [sys.executable, "-m", "holdem_mappo.train", "--type", kind, "--seed", str(args.seed),
                           "--out", str(out), *extra]))
    print(f"{len(jobs)} runs to do, {args.workers} at a time. Logs: <run folder>/stdout.log", flush=True)

    running, failed, tries = [], [], {}
    try:
        while jobs or running:
            while jobs and len(running) < args.workers:
                out, cmd = jobs.pop(0)
                out.mkdir(parents=True, exist_ok=True)
                log = open(out / "stdout.log", "a", encoding="utf8")
                running.append((out, cmd, spawn(cmd, log, env), log))
                print(f"{time.strftime('%H:%M:%S')} start: {out}", flush=True)
            for item in running[:]:
                out, cmd, proc, log = item
                if proc.poll() is None:
                    continue
                log.close()
                running.remove(item)
                if proc.returncode == 0 and (out / "done.json").exists():
                    print(f"{time.strftime('%H:%M:%S')} done: {out}", flush=True)
                    continue
                tries[out] = tries.get(out, 0) + 1
                if tries[out] <= args.retries:
                    print(f"{time.strftime('%H:%M:%S')} exit {proc.returncode}: {out} -> resuming "
                          f"(retry {tries[out]}/{args.retries})", flush=True)
                    jobs.insert(0, (out, cmd))
                    time.sleep(5)
                else:
                    print(f"{time.strftime('%H:%M:%S')} FAILED (exit {proc.returncode}): {out}", flush=True)
                    failed.append(out)
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nStopping all runs; re-run the same command to resume.", flush=True)
        for _, _, proc, _ in running:
            proc.terminate()
        return 130
    if failed:
        print("Failed runs (see stdout.log, re-run to resume):", *failed, sep="\n  ")
        return 1
    print("All runs complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
