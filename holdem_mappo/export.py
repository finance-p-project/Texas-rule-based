"""Write an entry policy file from a training checkpoint, e.g. to submit the policy of an earlier update.

    python -m holdem_mappo.export runs_nl/A_s42/checkpoint_prev.pt results_nl/A_s42/final_policy.pt

The file has the same format as the final_policy.pt written by train.py (actors only).
"""
import argparse
from pathlib import Path

import torch

from holdem_common import VERSION as ENGINE_VERSION
from .features import ACTOR_DIM, CRITIC_DIM


def export(ckpt_path, out_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    per_update = cfg["n_tables"] * cfg["hands_per_table"]
    actors = [{k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")} for sd in ck["nets"]]
    policy = {"config": cfg, "type": cfg["type"], "hidden": cfg["hidden"], "actor_dim": ACTOR_DIM,
              "critic_dim": CRITIC_DIM, "engine_version": ENGINE_VERSION,
              "trained_hands": ck["update"] * per_update, "update": ck["update"], "actors": actors}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy, out_path)
    return policy, ck


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args(argv)
    policy, ck = export(args.checkpoint, args.out)
    print(f"{policy['type']}: update {policy['update']}, {policy['trained_hands']:,} hands -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
