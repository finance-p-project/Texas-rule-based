"""Team 4: the frozen final A2C-A policy selected by the internal league."""
import gzip
import hashlib
import json
from pathlib import Path

import holdem_common.engine as engine
from holdem_common import VERSION
from experiments.a2c_common.model import Team


def load(entry_dir):
    """Load the unchanged final policy; all action randomness comes from act's rng."""
    with gzip.open(Path(entry_dir) / "final_policy.json.gz", "rt", encoding="utf-8") as f:
        saved = json.load(f)
    if saved.get("format") != "common-a2c-v1":
        raise ValueError("Unsupported A2C policy format")
    if saved.get("engine_version") != VERSION:
        raise ValueError("Policy/common engine version mismatch")
    current_hash = hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()
    if saved.get("engine_sha256") != current_hash:
        raise ValueError("Policy was trained with different common engine code")
    if saved.get("completed") != 1_000_000 or saved.get("provisional") is not False:
        raise ValueError("Expected the completed one-million-hand policy")
    if saved["team"]["config"]["mode"] != "A":
        raise ValueError("Team 4 submits the selected A policy only")
    policy = Team.restore(saved["team"])
    if policy.training or policy.share:
        raise ValueError("Expected a frozen non-sharing A policy")
    return policy
