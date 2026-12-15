"""Pre-tournament check of every entry: rule fields, loading, legal play, reproducibility and act() time.

    python -m tournament.validate                    # all entries
    python -m tournament.validate --only team5       # one entry

Runs on every pull request that touches tournament/ (see .github/workflows/tournament-validate.yml).
The deals here are a smoke test against the fixed bots, not an evaluation.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # PR 11 rules, "제출물": one thread
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

from holdem_common import BOTS, VERSION as ENGINE_VERSION  # noqa: E402
from holdem_common.match import Timed, duplicate_match  # noqa: E402
from . import entries  # noqa: E402

ACT_LIMIT_MS = 10.0  # PR 11 rules, "제출물"
CHECK_SEED = 7       # smoke-test seed; neither the validation seed (1000) nor the tournament seed


def one_thread():
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:  # torch absent, or interop threads already fixed in this process
        pass


def validate(folder, deals):
    r = {"entry": folder.name, "ok": False, "problems": entries.check_record(folder)}
    if r["problems"]:
        return r
    e = entries.read(folder)
    r.update(team=e["team"], team_name=e["team_name"], algorithm=e["algorithm"], type=e["type"])
    try:
        timed = Timed(entries.load(folder))
        vs = {}
        for name, bot in BOTS.items():  # an illegal action raises inside the engine
            vs[name] = round(duplicate_match(timed, bot(), deals, CHECK_SEED)["bb100"], 1)
        r["smoke_bb100"] = vs
        r["act_ms_mean"], r["act_ms_worst"], r["act_calls"] = timed.mean_ms(), 1000 * timed.worst, timed.calls
        if not r["act_ms_mean"] <= ACT_LIMIT_MS:
            r["problems"].append(f"act() mean {r['act_ms_mean']:.2f} ms exceeds {ACT_LIMIT_MS} ms (PR 11 rules, '제출물')")
        # Same seed, fresh policy: same result (randomness must come from the rng the engine passes in)
        again = [duplicate_match(entries.load(folder), BOTS["tight"](), deals, CHECK_SEED)["bb100"] for _ in range(2)]
        if again[0] != again[1] or round(again[0], 1) != vs["tight"]:
            r["problems"].append("not reproducible: draw all randomness from the rng passed to act()")
    except Exception as err:
        r["problems"].append(f"{type(err).__name__}: {err}")
        r["traceback"] = traceback.format_exc(limit=5)
    r["ok"] = not r["problems"]
    return r


def summary(results):
    lines = [f"## 제출 검사 (엔진 {ENGINE_VERSION})", "",
             "| 폴더 | 팀 | 알고리즘 | 유형 | 결과 | act() 평균 ms | 봇 상대 (무작위 / 타이트 / 스테이션) |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        bots = " / ".join(f"{r['smoke_bb100'][b]:+.0f}" for b in BOTS) if "smoke_bb100" in r else "-"
        ms = f"{r['act_ms_mean']:.2f}" if "act_ms_mean" in r else "-"
        lines.append(f"| {r['entry']} | {r.get('team_name', '-')} | {r.get('algorithm', '-')} | {r.get('type', '-')} | "
                     f"{'통과' if r['ok'] else '실패'} | {ms} | {bots} |")
    for r in results:
        if r["problems"]:
            lines += ["", f"**{r['entry']} 문제**"] + [f"- {x}" for x in r["problems"]]
    lines += ["", "봇 상대 값은 적은 배분으로 돌린 동작 확인용입니다. 성적으로 읽지 마세요."]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=entries.ROOT)
    p.add_argument("--only", nargs="*", help="entry folder names (default: all)")
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("tournament_out/validate.json"))
    args = p.parse_args(argv)
    one_thread()
    todo = [f for f in entries.folders(args.root) if not args.only or f.name in args.only]
    if not todo:
        if args.only:
            raise SystemExit(f"no entry named {args.only}")
        print("no entries yet (entries/team<N>/); nothing to check")
        return 0
    t0 = time.time()
    results = [validate(f, args.deals) for f in todo]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    text = summary(results)
    print(text)
    print(f"\n({time.time() - t0:.0f}s)")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
