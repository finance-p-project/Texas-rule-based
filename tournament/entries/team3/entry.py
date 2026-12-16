"""Team 3: load the frozen, trained PPO-Clip type D policy."""
from ppo_common.model import load_policy

def load(entry_dir):
    return load_policy(entry_dir / "policy.npz")
