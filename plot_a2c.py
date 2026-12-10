"""Plot recorded A2C measurements; requires optional matplotlib."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main(root):
    out=root/'figures';out.mkdir(exist_ok=True)
    curves=read(root/'learning_curves.csv')
    colors=dict(A='#3874cb',B='#ee8c39',C='#289c88',D='#9d59b4')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,opp in zip(axs,['initial_same_type','random','calling']):
        for mode,color in colors.items():
            data=[r for r in curves if r['model']==mode and r['opponent']==opp]
            steps=sorted({int(r['hand']) for r in data})
            vals=[np.array([float(r['team_bb_per_100']) for r in data if int(r['hand'])==step]) for step in steps]
            mean=np.array([v.mean() for v in vals]);std=np.array([v.std(ddof=1) if len(v)>1 else 0 for v in vals])
            ax.plot(steps,mean,label=mode,color=color)
            ax.fill_between(steps,mean-std,mean+std,color=color,alpha=.12)
        ax.set(title=opp.replace('_',' '),xlabel='Training hands per type',ylabel='Team BB / 100')
        ax.axhline(0,color='#999',lw=.7);ax.grid(alpha=.15);ax.legend()
    fig.suptitle('A2C fixed-opponent learning curves | mean +/- sample SD across training seeds')
    fig.savefig(out/'benchmarks.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    for mode,color in colors.items():
        data=[r for r in curves if r['model']==mode and r['opponent']=='initial_same_type']
        steps=sorted({int(r['hand']) for r in data})
        values=[np.array([float(r['fixed_probe_entropy']) for r in data if int(r['hand'])==s]) for s in steps]
        mean=np.array([v.mean() for v in values]);std=np.array([v.std(ddof=1) if len(v)>1 else 0 for v in values])
        ax.plot(steps,mean,label=mode,color=color);ax.fill_between(steps,mean-std,mean+std,color=color,alpha=.12)
    ax.set(title='Masked entropy on fixed initial probe observations',xlabel='Training hands per type',ylabel='Entropy (nats)',ylim=(0,np.log(3)+.05))
    ax.grid(alpha=.15);ax.legend();fig.savefig(out/'probe_entropy.png',dpi=180);plt.close(fig)
    rows=read(root/'matrix_summary.csv');matrix=np.empty((4,4));sd=np.empty((4,4))
    for r in rows:
        i='ABCD'.index(r['row']);j='ABCD'.index(r['column'])
        matrix[i,j]=float(r['mean_team_bb_per_100']);sd[i,j]=float(r['std_across_training_seeds']) if r['std_across_training_seeds'] else np.nan
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained');bound=max(1,float(abs(matrix).max()))
    im=ax.imshow(matrix,cmap='RdBu',vmin=-bound,vmax=bound)
    for i in range(4):
        for j in range(4):
            label=f'SD {sd[i,j]:.1f}' if np.isfinite(sd[i,j]) else 'SD n/a'
            ax.text(j,i,f'{matrix[i,j]:+.1f}\n{label}',ha='center',va='center',color='white' if abs(matrix[i,j])>bound*.65 else '#222')
    ax.set(xticks=range(4),yticks=range(4),xticklabels=list('ABCD'),yticklabels=list('ABCD'),xlabel='Opponent',ylabel='Row team',title='Final matchup: team BB / 100\nMean and sample SD across training seeds; not confidence intervals')
    fig.colorbar(im,ax=ax);fig.savefig(out/'matrix.png',dpi=180);plt.close(fig)
    print('Saved:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
