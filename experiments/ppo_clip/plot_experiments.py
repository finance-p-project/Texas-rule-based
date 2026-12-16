"""Render the three experiment comparison and per-stage briefing charts."""
import argparse
from pathlib import Path

from run_experiments import MODES, PHASES, read_csv
from plot_results import main as plot_one
import matplotlib.pyplot as plt
import numpy as np

LABELS = dict(base='100k base / self-play', extra_self='Base + fixed same-type',
              extra_mix='Base + mixed opponents')
COLORS = dict(base='#64748b', extra_self='#2563eb', extra_mix='#0d9488')


def main(root):
    root = Path(root)
    stages = [p for p in PHASES if (root/p/'rankings.csv').exists()]
    if not stages:
        raise ValueError('No completed stage. Run run_experiments.py first.')
    for stage in stages:
        plot_one(root/stage)
    figures = root/'figures'
    figures.mkdir(exist_ok=True)
    rows = read_csv(root/'reference_comparison.csv')
    ranking = read_csv(root/'rankings_all.csv')
    settings = __import__('json').loads((root/'settings.json').read_text())
    labels = dict(LABELS, base=f"{settings['base']:,} base self-play")
    x = np.arange(len(MODES))
    width = .75/len(stages)
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    for i, stage in enumerate(stages):
        offsets = x+(i-(len(stages)-1)/2)*width
        for ax, table, sd_key in ((axes[0],rows,'sd_across_training_seeds'),
                                    (axes[1],ranking,'std_across_training_seeds')):
            lookup = {r['model']:r for r in table if r['stage']==stage}
            values = [float(lookup[m]['mean_bb_per_100']) for m in MODES]
            sd = [float(lookup[m][sd_key] or 0) for m in MODES]
            count = int(lookup['A']['training_seeds'])
            ax.bar(offsets, values, width=width*.95, yerr=sd if count>1 else None,
                   capsize=3, color=COLORS[stage], label=labels[stage])
    for ax, title in zip(axes, ('Same reference opponents across stages',
                                'Within-stage round robin (relative ranking)')):
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set_xticks(x,MODES)
        ax.set_xlabel('Model type')
        ax.set_ylabel('Team BB / 100 hands')
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    handles, legends = axes[0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='lower center',ncol=min(3,len(stages)),frameon=False)
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(figures/'experiment_comparison.png',dpi=180)
    plt.close(fig)

    if (root/'improvement.csv').exists() and len(stages)==3:
        rows = read_csv(root/'improvement.csv')
        comparisons = [('more_selfplay','Extra self-play minus base'),
                       ('mixed_vs_base','Mixed minus base'),
                       ('mixed_vs_equal_budget_selfplay','Mixed minus equal-budget self-play')]
        fig, axes = plt.subplots(1,3,figsize=(13,4.5),sharey=True)
        for ax,(key,title) in zip(axes,comparisons):
            lookup = {r['model']:r for r in rows if r['comparison']==key}
            vals = [float(lookup[m]['mean_delta_bb_per_100']) for m in MODES]
            sd = [float(lookup[m]['sd_of_paired_seed_deltas'] or 0) for m in MODES]
            ax.bar(MODES,vals,yerr=sd if int(lookup['A']['training_seeds'])>1 else None,
                   capsize=4,color=['#2563eb' if v>=0 else '#dc2626' for v in vals])
            ax.axhline(0,color='#555',linewidth=.8)
            ax.set_title(title,fontsize=10)
            ax.set_xlabel('Model type')
            ax.grid(axis='y',alpha=.2)
        axes[0].set_ylabel('Change vs same reference pool (BB/100)')
        fig.suptitle('Paired changes across training seeds (bars: mean; error bars: SD)',fontsize=12)
        fig.tight_layout()
        fig.savefig(figures/'improvement.png',dpi=180)
        plt.close(fig)

    # Fixed opponents used in the learning curves are shared across the phases.
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
    for mode,ax in zip(MODES,axes.ravel()):
        for stage in stages:
            rows=read_csv(root/stage/'learning_curves.csv')
            rows=[r for r in rows if r['model']==mode and r['opponent']=='initial_same_type']
            hands=sorted({int(r['hand']) for r in rows})
            means=[np.mean([float(r['team_bb_per_100']) for r in rows if int(r['hand'])==h]) for h in hands]
            ax.plot(hands,means,marker='o',markersize=3,color=COLORS[stage],label=labels[stage])
        ax.axhline(0,color='#888',linewidth=.8)
        ax.axvline(settings['base'],color='#aaa',linestyle=':',linewidth=1)
        ax.set_title(f'Type {mode}')
        ax.set_xlabel('Cumulative training hands')
        ax.set_ylabel('BB/100 vs same frozen initial type')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures/'continuation_curves.png',dpi=180)
    plt.close(fig)
    print(f'Combined charts: {figures.resolve()}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
