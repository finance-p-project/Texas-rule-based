"""Combine the pairing results into the standings (PR 11 rules, section 8) and build the results site.

    python -m tournament.aggregate --pairs tournament_out/pairs --site tournament_out/site

Rank = mean BB/100 over a team's pairings. A pairing whose 95% interval contains 0 is marked uncertain.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from holdem_common import VERSION as ENGINE_VERSION
from . import entries

SITE = Path(__file__).resolve().parent / "site"


def standings(pair_results, records):
    teams = sorted(records)
    score = {t: [] for t in teams}
    matrix = {t: {} for t in teams}
    for r in pair_results:
        uncertain = abs(r["bb100"]) <= r["ci95"]
        for x, y, sign in ((r["a"], r["b"], 1), (r["b"], r["a"], -1)):
            score[x].append(sign * r["bb100"])
            matrix[x][y] = {"bb100": sign * r["bb100"], "ci95": r["ci95"], "uncertain": uncertain}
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
    lines = [f"# 대회 결과", "",
             f"엔진 {meta['engine_version']}, 평가 시드 {meta['seed']}, 대진당 {meta['deals']:,} 배분(자리 바꿔 "
             f"{2 * meta['deals']:,}판), 커밋 `{meta['commit']}`", "",
             "| 순위 | 팀 | 알고리즘 | 유형 | 평균 BB/100 | 이긴 대진 | act() ms |", "|---|---|---|---|---|---|---|"]
    for row in table:
        lines.append(f"| {row['rank']} | {row['team']} {row['team_name']} | {row['algorithm']} | {row['type']} | "
                     f"{row['mean_bb100']:+.1f} | {row['wins']} / {len(order) - 1} | {row['act_ms']:.2f} |")
    lines += ["", "## 대진표 (행 팀 기준 BB/100, `?` = 95% 구간이 0을 포함)", "",
              "| | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for x in order:
        cells = ["-" if x == y else f"{matrix[x][y]['bb100']:+.1f} ± {matrix[x][y]['ci95']:.1f}"
                 f"{' ?' if matrix[x][y]['uncertain'] else ''}" for y in order]
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, default=Path("tournament_out/pairs"))
    p.add_argument("--root", type=Path, default=entries.ROOT)
    p.add_argument("--site", type=Path, default=Path("tournament_out/site"))
    p.add_argument("--commit", default=None)
    args = p.parse_args(argv)
    results = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(args.pairs.glob("*_vs_*.json"))]
    if not results:
        raise SystemExit(f"no pairing results in {args.pairs}")
    seeds, deals = {r["seed"] for r in results}, {r["deals"] for r in results}
    if len(seeds) != 1 or len(deals) != 1 or {r["engine_version"] for r in results} != {ENGINE_VERSION}:
        raise SystemExit("pairings were run with different seeds, deal counts or engine versions")
    records = {f.name: entries.read(f) for f in entries.folders(args.root)}
    table, matrix = standings(results, records)
    meta = {"engine_version": ENGINE_VERSION, "seed": seeds.pop(), "deals": deals.pop(),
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
