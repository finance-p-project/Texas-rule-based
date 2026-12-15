"""Run many (seed, critic) training runs in parallel processes. Safe to re-run: finished runs
are skipped and unfinished ones resume from their last checkpoint.

    python -m holdem_ppo.run_all --seeds 42 43 --critic local global --total-hands 200000 --workers 4

Runs with the most work left start first. A run that exits with an error is resumed again
automatically (--retries times). On Windows each run gets no console of its own, so a console
close / Ctrl+C event aimed at the launcher's window cannot kill the runs; Ctrl+C in the launcher
still stops everything.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PREFIX = {"local": "ippo", "team": "mappo_team", "global": "mappo"}
DEFAULT_TOTAL_HANDS = 1_000_000
HANDS_PER_UPDATE = 4096           # n_tables * hands_per_table with the defaults
COST = {"local": 1.0, "team": 1.15, "global": 1.35}   # relative time per hand


def remaining_work(out, critic):
    """Rough remaining cost, used only to start the longest runs first."""
    total = DEFAULT_TOTAL_HANDS
    cfg = out / "config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text(encoding="utf8"))
            total = c.get("total_hands", total)
        except (OSError, ValueError):
            pass
    done = 0
    log = out / "train_log.csv"
    if log.exists():
        with log.open(encoding="utf8") as f:
            done = max(0, sum(1 for _ in f) - 1) * HANDS_PER_UPDATE
    return max(0, total - done) * COST[critic]


def spawn(cmd, log):
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    p.add_argument("--critic", nargs="+", choices=["local", "team", "global"], default=["local", "global"])
    p.add_argument("--workers", type=int, default=12, help="parallel processes (keep below CPU thread count)")
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--retries", type=int, default=3, help="automatic resumes per run after an error exit")
    p.add_argument("--log", type=Path, help="append the launcher's own output to this file "
                   "(needed under pythonw.exe, which has no console)")
    args, extra = p.parse_known_args()  # anything else (e.g. --total-hands) goes to every run
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log, "a", encoding="utf8", buffering=1)

    jobs = []
    for critic in args.critic:
        for seed in args.seeds:
            out = args.root / f"{PREFIX[critic]}_s{seed}"
            if (out / "done.json").exists():
                print(f"skip (done): {out}")
                continue
            cmd = [sys.executable, "-m", "holdem_ppo.train", "--seed", str(seed), "--critic", critic,
                   "--out", str(out), *extra]
            jobs.append((remaining_work(out, critic), out, cmd))
    jobs.sort(key=lambda j: -j[0])
    jobs = [(out, cmd) for _, out, cmd in jobs]
    print(f"{len(jobs)} runs to do, {args.workers} at a time. Logs: <run folder>/stdout.log", flush=True)

    running, failed, tries = [], [], {}
    try:
        while jobs or running:
            while jobs and len(running) < args.workers:
                out, cmd = jobs.pop(0)
                out.mkdir(parents=True, exist_ok=True)
                log = open(out / "stdout.log", "a", encoding="utf8")
                running.append((out, cmd, spawn(cmd, log), log))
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
