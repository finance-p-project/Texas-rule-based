"""One tournament pairing (PR 11 rules, section 8): duplicate evaluation on the common engine.

    python -m tournament.run_pair --a team1 --b team2 --seed <tournament seed> --deals 50000

Writes <out>/<a>_vs_<b>.json. The tournament workflow runs every pairing as its own job.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # rules 7: one thread
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from holdem_common import VERSION as ENGINE_VERSION  # noqa: E402
from holdem_common.match import Timed, duplicate_match  # noqa: E402
from . import entries  # noqa: E402
from .validate import one_thread  # noqa: E402

RESERVED_SEEDS = {42, 1000}  # training and validation seeds (rules 6)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--deals", type=int, default=50_000)
    p.add_argument("--root", type=Path, default=entries.ROOT)
    p.add_argument("--out", type=Path, default=Path("tournament_out/pairs"))
    args = p.parse_args(argv)
    if args.seed in RESERVED_SEEDS:
        raise SystemExit(f"seed {args.seed} is the training or validation seed; the tournament uses another one")
    one_thread()
    fa, fb = args.root / args.a, args.root / args.b
    for f in (fa, fb):
        problems = entries.check_record(f)
        if problems:
            raise SystemExit(f"{f.name}: " + "; ".join(problems))
    a, b = Timed(entries.load(fa)), Timed(entries.load(fb))
    t0 = time.time()
    r = duplicate_match(a, b, args.deals, args.seed)
    out = {
        "a": args.a, "b": args.b, "bb100": r["bb100"], "ci95": r["ci95"], "deals": r["deals"],
        "hands": 2 * r["deals"], "seed": r["seed"], "engine_version": ENGINE_VERSION,
        "act_ms": {args.a: a.mean_ms(), args.b: b.mean_ms()},
        "act_ms_worst": {args.a: 1000 * a.worst, args.b: 1000 * b.worst},
        "elapsed_seconds": time.time() - t0, "commit": os.environ.get("GITHUB_SHA"),
        "entries": {args.a: entries.fingerprint(fa), args.b: entries.fingerprint(fb)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.a}_vs_{args.b}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{args.a} vs {args.b}: {out['bb100']:+.2f} +- {out['ci95']:.2f} BB/100 "
          f"({out['hands']:,} hands, {out['elapsed_seconds']:.0f}s) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
