"""Team 2: frozen V4 PPO-C, trained on PR #12 common engine."""
import numpy as np
from holdem_v4_common.adapter import Team

ENGINE_COMMIT = "5bd68f7836511b18dda26f8630dfd72d0eb4bb0f"

class FrozenActor:
    """Same NumPy actor forward pass and masked sampling as train.Policy.act_only.
    Import no training module: tournament.validate already sets Torch threads.
    """
    def __init__(self, weights):
        self.params = tuple(
            (weights[name + ".weight"].detach().cpu().numpy().copy(),
             weights[name + ".bias"].detach().cpu().numpy().copy())
            for name in ("fc1", "fc2", "actor")
        )

    def act_only(self, x, legal, rng):
        (w,b),(w2,b2),(wa,ba)=self.params
        h=np.tanh(w2@np.tanh(w@x+b)+b2)
        logits=wa@h+ba
        mask=np.zeros(4,bool); mask[list(legal)]=True
        z=logits[mask].astype(np.float64)
        prob=np.exp(z-z.max()); prob/=prob.sum()
        return int(rng.choices(np.flatnonzero(mask).tolist(),weights=prob.tolist(),k=1)[0])

def load(entry_dir):
    import torch
    # Frozen original checkpoint, not a retrained or converted policy.
    data=torch.load(entry_dir / "final_policy.pt",map_location="cpu",weights_only=True)
    cfg=data["config"]
    if (data["mode"]!="C" or data["hands"]!=1000000 or cfg["seed"]!=42
            or cfg["engine_commit"]!=ENGINE_COMMIT or len(data["weights"])!=1):
        raise ValueError("Unexpected team2 model")
    return Team([FrozenActor(data["weights"][0])],share=False,
                samples=cfg["equity_samples"],record=False)
