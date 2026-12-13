"""Learning-curve figures from finished runs (mean over seeds, shaded 95% CI across seeds).

    python -m holdem_ppo.plot_curves --root runs/main --out results/curves
"""
import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams.update({
    "font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})
TEAM = {"I": ("I팀 (개인 보상)", "#257de0", "-"), "C": ("C팀 (팀 보상)", "#f47230", "--")}
COND = {"ippo": "IPPO", "mappo_team": "MAPPO (팀 정보)", "mappo": "MAPPO (전체 정보)"}
TEXT = "#333333"


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(root, cond, name):
    runs = sorted(glob.glob(str(Path(root) / f"{cond}_s*" / name)))
    rows = [read(r) for r in runs]
    n = min(len(r) for r in rows)
    return [r[:n] for r in rows], len(runs)


def col(rows, key, smooth=1):
    a = np.array([[float(x[key]) if x[key] not in ("", "nan") else np.nan for x in r] for r in rows])
    if smooth > 1:
        k = np.ones(smooth) / smooth
        a = np.array([np.convolve(np.nan_to_num(s, nan=np.nanmean(s)), k, mode="same") for s in a])
        a[:, :smooth // 2] = np.nan
        a[:, -(smooth // 2):] = np.nan
    return a


def band(ax, x, a, team):
    name, color, ls = TEAM[team]
    m = np.nanmean(a, 0)
    n = np.sum(~np.isnan(a), 0)
    se = np.nanstd(a, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    ci = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * se
    ax.fill_between(x, m - ci, m + ci, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, m, color=color, linestyle=ls, linewidth=2, label=name)
    return m


def pair(ax, x, getter):
    """Plot both teams and direct-label the line ends, pushing the labels apart when they would collide."""
    ends = {}
    for team in ("I", "C"):
        m = band(ax, x, getter(team), team)
        i = np.where(~np.isnan(m))[0][-1]
        ends[team] = (x[i], m[i])
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)
    (xi, yi), (xc, yc) = ends["I"], ends["C"]
    if abs(yi - yc) < gap:
        mid = (yi + yc) / 2
        yi, yc = (mid + gap / 2, mid - gap / 2) if yi >= yc else (mid - gap / 2, mid + gap / 2)
    for team, (xe, _), y in (("I", ends["I"], yi), ("C", ends["C"], yc)):
        ax.annotate(team + "팀", (xe, ends[team][1]), xytext=(xe, y), textcoords="data",
                    va="center", fontsize=9, color=TEXT, fontweight="bold")
        ax.texts[-1].set_position((xe + 0.012 * (x[-1] - x[0]) * 2, y))


def available(root):
    return [c for c in COND if glob.glob(str(Path(root) / f"{c}_s*" / "done.json"))]


def xhands(rows):
    return np.array([float(x["hands"]) for x in rows[0]]) / 1e6


def fig_i_vs_c(root, out):
    conds = available(root)
    fig, axes = plt.subplots(1, len(conds), figsize=(5.5 * len(conds), 4), sharey=True)
    for ax, cond in zip(np.atleast_1d(axes), conds):
        rows, n = load(root, cond, "eval_log.csv")
        x = xhands(rows)
        a = col(rows, "I_vs_C_bb100")
        m = np.nanmean(a, 0)
        ci = stats.t.ppf(0.975, n - 1) * np.nanstd(a, 0, ddof=1) / np.sqrt(n)
        for s in a:
            ax.plot(x, s, color="#257de0", alpha=0.18, linewidth=1)
        ax.fill_between(x, m - ci, m + ci, color="#257de0", alpha=0.18, linewidth=0)
        ax.plot(x, m, color="#257de0", linewidth=2, marker="o", markersize=4)
        ax.axhline(0, color="#777777", linewidth=1)
        ax.set_title(f"{COND[cond]}  (시드 {n}개)", color=TEXT)
        ax.set_xlabel("학습한 판 수 (백만)")
        ax.annotate(f"최종 {m[-1]:+.1f} ± {ci[-1]:.1f}", (x[-1], m[-1]), xytext=(-8, 14),
                    textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    axes[0].set_ylabel("I팀 vs C팀  BB/100 (I팀 기준)")
    fig.suptitle("I팀 vs C팀 직접 대결 (복기식 평가, 평균 ± 95% 구간, 옅은 선 = 개별 시드)", color=TEXT)
    fig.savefig(out / "1_i_vs_c.png")
    plt.close(fig)


def fig_vs_bots(root, out):
    bots = [("tight", "타이트 봇"), ("station", "콜링 스테이션"), ("random", "무작위 봇")]
    conds = available(root)
    fig, axes = plt.subplots(len(conds), 3, figsize=(13, 3.5 * len(conds)), sharex=True, squeeze=False)
    for r, cond in enumerate(conds):
        rows, n = load(root, cond, "eval_log.csv")
        x = xhands(rows)
        for c, (bot, title) in enumerate(bots):
            ax = axes[r, c]
            pair(ax, x, lambda t: col(rows, f"{t}_vs_{bot}_bb100"))
            ax.axhline(0, color="#777777", linewidth=1)
            ax.set_title(f"{COND[cond]} · vs {title}", color=TEXT)
            if c == 0:
                ax.set_ylabel("BB/100")
            if r == len(conds) - 1:
                ax.set_xlabel("학습한 판 수 (백만)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(f"고정 봇 상대 성적 (복기식 평가, 시드 평균 ± 95% 구간)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "2_vs_bots.png")
    plt.close(fig)


def fig_train_stats(root, out):
    stats_ = [("entropy", "정책 엔트로피"), ("explained_var", "critic explained variance"),
              ("approx_kl", "approx KL (업데이트 크기)")]
    conds = available(root)
    fig, axes = plt.subplots(len(conds), 3, figsize=(13, 3.5 * len(conds)), sharex=True, squeeze=False)
    for r, cond in enumerate(conds):
        rows, n = load(root, cond, "train_log.csv")
        x = xhands(rows)
        for c, (key, title) in enumerate(stats_):
            ax = axes[r, c]
            pair(ax, x, lambda t: col(rows, f"{t}_{key}", smooth=9))
            ax.set_title(f"{COND[cond]} · {title}", color=TEXT)
            if r == len(conds) - 1:
                ax.set_xlabel("학습한 판 수 (백만)")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("학습 상태 지표 (업데이트 9회 이동평균, 시드 평균 ± 95% 구간)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "3_train_stats.png")
    plt.close(fig)


def fig_actions(root, out):
    kinds = [("fold", "폴드"), ("check", "체크"), ("call", "콜"), ("bet", "벳"), ("raise", "레이즈")]
    conds = available(root)
    fig, axes = plt.subplots(len(conds), 5, figsize=(16, 3.25 * len(conds)), sharex=True, squeeze=False)
    for r, cond in enumerate(conds):
        rows, n = load(root, cond, "train_log.csv")
        x = xhands(rows)
        for c, (key, title) in enumerate(kinds):
            ax = axes[r, c]
            pair(ax, x, lambda t: col(rows, f"{t}_rate_{key}", smooth=9) * 100)
            ax.set_title(f"{COND[cond]} · {title}", color=TEXT)
            if c == 0:
                ax.set_ylabel("행동 비율 (%)")
            if r == len(conds) - 1:
                ax.set_xlabel("학습한 판 수 (백만)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("행동 비율 변화 (학습 중 전체 테이블, 업데이트 9회 이동평균, 시드 평균 ± 95% 구간)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "4_actions.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs/main")
    p.add_argument("--out", type=Path, default=Path("results/curves"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_i_vs_c, fig_vs_bots, fig_train_stats, fig_actions):
        f(args.root, args.out)
        print("saved", f.__name__)
    print("->", args.out.resolve())


if __name__ == "__main__":
    main()
