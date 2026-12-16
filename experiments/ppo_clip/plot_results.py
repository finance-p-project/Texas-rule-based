"""Generate briefing charts from a completed PPO experiment folder."""

import argparse
from pathlib import Path

from run_ppo import MODES, read_csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS = dict(A='#2563eb', B='#0d9488', C='#d97706', D='#9333ea')


def main(root):
    ranking = read_csv(root / 'rankings.csv')
    matrix_rows = read_csv(root / 'matrix_summary.csv')
    curves = read_csv(root / 'learning_curves.csv')
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    labels = [row['model'] for row in ranking]
    scores = [float(row['mean_bb_per_100']) for row in ranking]
    errors = [float(row['std_across_training_seeds'] or 0) for row in ranking]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(labels, scores, yerr=errors if int(ranking[0]['training_seeds']) > 1 else None,
           capsize=5, color=[COLORS[m] for m in labels])
    ax.axhline(0, color='#525252', linewidth=.8)
    ax.set_ylabel('Team BB per 100 hands')
    ax.set_title('PPO: mean against the other three types')
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figures / 'ranking.png', dpi=170)
    plt.close(fig)

    lookup = {(row['row'], row['column']): float(row['mean_team_bb_per_100'])
              for row in matrix_rows}
    matrix = np.array([[lookup[a, b] for b in MODES] for a in MODES])
    limit = max(float(np.abs(matrix).max()), 1)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(matrix, cmap='RdBu', vmin=-limit, vmax=limit)
    ax.set_xticks(range(4), MODES)
    ax.set_yticks(range(4), MODES)
    ax.set_xlabel('Opponent')
    ax.set_ylabel('Scored team')
    ax.set_title('PPO: paired evaluation, BB/100')
    for y, x in np.ndindex(matrix.shape):
        ax.text(x, y, f'{matrix[y, x]:+.1f}', ha='center', va='center',
                color='white' if abs(matrix[y, x]) > .58 * limit else '#222222')
    fig.colorbar(image, ax=ax, shrink=.85)
    fig.tight_layout()
    fig.savefig(figures / 'matchup_matrix.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, opponent, title in zip(axes, ('initial_same_type', 'random', 'calling'),
                                  ('Frozen initial', 'Random', 'Always check/call')):
        for mode in MODES:
            records = [r for r in curves if r['model'] == mode and r['opponent'] == opponent]
            hands = sorted({int(r['hand']) for r in records})
            if not hands:
                continue
            means = [np.mean([float(r['team_bb_per_100']) for r in records
                              if int(r['hand']) == h]) for h in hands]
            ax.plot(hands, means, marker='o', markersize=3, label=mode, color=COLORS[mode])
        ax.axhline(0, color='#888888', linewidth=.8)
        ax.set_title(title)
        ax.set_xlabel('Training hands')
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Team BB/100 vs fixed opponent')
    axes[-1].legend(title='Type')
    fig.tight_layout()
    fig.savefig(figures / 'learning_curves.png', dpi=170)
    plt.close(fig)
    print(f'Saved charts: {figures.resolve()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder)
