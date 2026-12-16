"""Frozen Type B policy; same inference implementation as internal evaluation."""
import torch
from nashpg_common_check.model import model_from_checkpoint
from nashpg_common_check.policy import Policy

def load(entry_dir):
    d = torch.load(entry_dir / "final_policy.pt", map_location="cpu", weights_only=True)
    if d["mode"] != "B" or d["hands"] != 1000000 or d["smoke"]:
        raise ValueError("Invalid Team 1 checkpoint")
    return Policy(model_from_checkpoint(d, "B").eval().requires_grad_(False))
