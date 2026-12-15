"""Combine the pairing results into the standings (PR 11 rules, section 8) and build the results site.

    python -m tournament.aggregate --pairs tournament_out/pairs --site tournament_out/site

Each pairing is played in ROUNDS rounds (seed, seed+1, seed+2) of the same number of deals. A pairing's result
pools its rounds: the mean of the round means, with the 95% interval of all its deals together (rebuilt exactly
from each round's mean and interval). Rank = mean pooled BB/100 over a team's pairings.
A pairing whose 95% interval contains 0 is marked uncertain.
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

from holdem_common import VERSION as ENGINE_VERSION
from . import entries
from .run_pair import ROUNDS

SITE = Path(__file__).resolve().parent / "site"
Z = 1.96


def pool(rounds):
    """Combine equal-size rounds into one sample of all their deals: mean and 95% interval in BB/100.

    Each round gives mean m_i and ci_i = Z * s_i / sqrt(n), so s_i (per-deal sd, BB/100 units) = ci_i * sqrt(n) / Z.
    The pooled variance adds the within-round and between-round parts, exactly as if all deals were one sample.
    """
    n = rounds[0]["deals"]
    big_n = n * len(rounds)
    m = sum(r["bb100"] for r in rounds) / len(rounds)
    within = sum((n - 1) * (r["ci95"] * math.sqrt(n) / Z) ** 2 for r in rounds)
    between = sum(n * (r["bb100"] - m) ** 2 for r in rounds)
    return m, Z * math.sqrt((within + between) / (big_n - 1) / big_n)


def combine(round_results):
    """Group round files by pairing; every pairing must have rounds 0..ROUNDS-1."""
    groups = {}
    for r in round_results:
        groups.setdefault((r["a"], r["b"]), {})[r["round"]] = r
    pairs = []
    for (a, b), by_round in sorted(groups.items()):
        if sorted(by_round) != list(range(ROUNDS)):
            raise SystemExit(f"{a} vs {b}: rounds {sorted(by_round)} found, need 0..{ROUNDS - 1}")
        rounds = [by_round[k] for k in range(ROUNDS)]
        bb, ci = pool(rounds)
        pairs.append({
            "a": a, "b": b, "bb100": bb, "ci95": ci, "deals": sum(r["deals"] for r in rounds),
            "hands": sum(r["hands"] for r in rounds),
            "rounds": [{"round": r["round"], "seed": r["seed"], "bb100": r["bb100"], "ci95": r["ci95"],
                        "elapsed_seconds": r["elapsed_seconds"]} for r in rounds],
            "act_ms": {t: sum(r["act_ms"][t] for r in rounds) / ROUNDS for t in (a, b)},
            "act_ms_worst": {t: max(r["act_ms_worst"][t] for r in rounds) for t in (a, b)},
            "entries": rounds[0]["entries"], "commit": rounds[0].get("commit"),
        })
        if any(r["entries"] != rounds[0]["entries"] for r in rounds):
            raise SystemExit(f"{a} vs {b}: rounds were played with different entry files")
    return pairs


def standings(pair_results, records):
    teams = sorted(records)
    score = {t: [] for t in teams}
    matrix = {t: {} for t in teams}
    for r in pair_results:
        uncertain = abs(r["bb100"]) <= r["ci95"]
        for x, y, sign in ((r["a"], r["b"], 1), (r["b"], r["a"], -1)):
            score[x].append(sign * r["bb100"])
            per_round = [sign * k["bb100"] for k in r["rounds"]]
            matrix[x][y] = {"bb100": sign * r["bb100"], "ci95": r["ci95"], "uncertain": uncertain,
                            "rounds": per_round, "round_wins": sum(v > 0 for v in per_round)}
    expected = len(teams) - 1
    missing = [t for t in teams if len(score[t]) != expected]
    if missing:
        raise SystemExit(f"pairings missing for {missing}: each team needs {expected}")
    act = {}
    for r in pair_results:
        for t, ms in r["act_ms"].items():
            act.setdefault(t, []).append(ms)
    table = [{
        "entry": t, "team": records[t]["team"], "team_name": records[t]["team_name"],
        "algorithm": records[t]["algorithm"], "type": records[t]["type"],
        "share": entries.TYPES[records[t]["type"]][2],
        "mean_bb100": sum(score[t]) / len(score[t]), "wins": sum(v > 0 for v in score[t]),
        "act_ms": sum(act[t]) / len(act[t]), "trained_hands": records[t]["trained_hands"],
    } for t in teams]
    table.sort(key=lambda row: row["mean_bb100"], reverse=True)
    for i, row in enumerate(table, 1):
        row["rank"] = i
    return table, matrix


def markdown(meta, table, matrix):
    order = [row["entry"] for row in table]
    seeds = ", ".join(str(s) for s in meta["seeds"])
    lines = ["# 대회 결과", "",
             f"엔진 {meta['engine_version']}, 대진당 {meta['rounds']}판전: 판마다 {meta['deals_per_round']:,} 배분"
             f"(자리 바꿔 {2 * meta['deals_per_round']:,}판), 평가 시드 {seeds}, 커밋 `{meta['commit']}`", "",
             "| 순위 | 팀 | 알고리즘 | 유형 | 평균 BB/100 | 이긴 대진 | act() ms |", "|---|---|---|---|---|---|---|"]
    for row in table:
        lines.append(f"| {row['rank']} | {row['team']} {row['team_name']} | {row['algorithm']} | {row['type']} | "
                     f"{row['mean_bb100']:+.1f} | {row['wins']} / {len(order) - 1} | {row['act_ms']:.2f} |")
    lines += ["", f"## 대진표 (행 팀 기준, {meta['rounds']}판 합산 BB/100 ± 95% 구간, `?` = 구간이 0을 포함)", "",
              "| | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for x in order:
        cells = ["-" if x == y else f"{matrix[x][y]['bb100']:+.1f} ± {matrix[x][y]['ci95']:.1f}"
                 f"{' ?' if matrix[x][y]['uncertain'] else ''}" for y in order]
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    lines += ["", "## 판별 결과 (행 팀 기준 BB/100, 판 1 / 판 2 / 판 3, 괄호는 이긴 판 수)", "",
              "| | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for x in order:
        cells = ["-" if x == y else " / ".join(f"{v:+.1f}" for v in matrix[x][y]["rounds"])
                 + f" ({matrix[x][y]['round_wins']}승)" for y in order]
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, default=Path("tournament_out/pairs"))
    p.add_argument("--root", type=Path, default=entries.ROOT)
    p.add_argument("--site", type=Path, default=Path("tournament_out/site"))
    p.add_argument("--commit", default=None)
    args = p.parse_args(argv)
    rounds = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(args.pairs.glob("*_vs_*_r*.json"))]
    if not rounds:
        raise SystemExit(f"no pairing results in {args.pairs}")
    base, deals = {r["tournament_seed"] for r in rounds}, {r["deals"] for r in rounds}
    if len(base) != 1 or len(deals) != 1 or {r["engine_version"] for r in rounds} != {ENGINE_VERSION}:
        raise SystemExit("rounds were run with different tournament seeds, deal counts or engine versions")
    if any(r["seed"] != r["tournament_seed"] + r["round"] for r in rounds):
        raise SystemExit("a round was not played with seed + round")
    results = combine(rounds)
    records = {f.name: entries.read(f) for f in entries.folders(args.root)}
    table, matrix = standings(results, records)
    base = base.pop()
    meta = {"engine_version": ENGINE_VERSION, "seed": base, "seeds": [base + k for k in range(ROUNDS)],
            "rounds": ROUNDS, "deals_per_round": deals.pop(), "deals": results[0]["deals"],
            "commit": args.commit or results[0].get("commit"),
            "evaluation_hands": sum(r["hands"] for r in results),
            "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    data = {"meta": meta, "standings": table, "matrix": matrix, "pairs": results,
            "entries": {k: {f: v for f, v in rec.items()} for k, rec in records.items()}}
    args.site.mkdir(parents=True, exist_ok=True)
    shutil.copy(SITE / "index.html", args.site / "index.html")
    (args.site / "data").mkdir(exist_ok=True)
    (args.site / "data" / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    text = markdown(meta, table, matrix)
    (args.site / "results.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
