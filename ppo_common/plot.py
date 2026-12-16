"""Create readable result graphics from the final validation CSV."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .provenance import ROOT

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument("--pilot",action="store_true");g.add_argument("--main",action="store_true")
    a=p.parse_args();profile="pilot" if a.pilot else "main";root=ROOT/"runs"/profile;v=root/"validation";out=v/"figures";out.mkdir(exist_ok=True)
    rows=read(v/"rankings.csv");types=[r["model"] for r in rows]; scores=[float(r["internal_bb100"]) for r in rows];bots=[float(r["bot_bb100"]) for r in rows]
    fig,ax=plt.subplots(figsize=(8,4.8));xx=np.arange(len(types));ax.bar(xx-.19,scores,.38,label="Internal league",color="#2e77ad");ax.bar(xx+.19,bots,.38,label="Fixed bots",color="#35a58b");ax.set_xticks(xx,types);ax.axhline(0,color="black",lw=.7);ax.set_ylabel("Team BB/100");ax.set_title("PPO-Clip — "+profile+" validation");ax.legend();fig.tight_layout();fig.savefig(out/"rankings.png",dpi=160);plt.close(fig)
    matrix=read(v/"matrix.csv");names=[r["model"] for r in matrix];m=np.array([[float(r[t]) if r[t] else np.nan for t in names] for r in matrix]);limit=max(1.,np.nanmax(abs(m)));fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(m,vmin=-limit,vmax=limit,cmap="RdBu",aspect="equal");ax.set_xticks(range(6),names);ax.set_yticks(range(6),names);ax.set(xlabel="Opponent",ylabel="Team",title="Internal league (BB/100)")
    for i in range(6):
        for j in range(6):ax.text(j,i,"—" if i==j else f"{m[i,j]:+.1f}",ha="center",va="center",color="white" if abs(m[i,j])>.6*limit else "black",fontsize=9)
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/"matrix.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for t in names:
        rs=read(root/t/"train.csv");y=np.array([float(r["train_team_bb100"]) for r in rs]);x=[int(r["hands"]) for r in rs];sm=np.array([y[max(0,i-4):i+1].mean() for i in range(len(y))]);ax.plot(x,sm,label=t)
    ax.axhline(0,color="black",lw=.7);ax.set(xlabel="Training hands",ylabel="5-block mean BB/100",title="Training opponents change; not a fixed validation curve");ax.legend(ncol=3);fig.tight_layout();fig.savefig(out/"training_trace.png",dpi=160);plt.close(fig)
    print(out)

if __name__=="__main__":main()
