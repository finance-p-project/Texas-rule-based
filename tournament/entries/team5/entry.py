"""Team 5 entry: MAPPO type A (individual actors, individual reward, no card sharing).

final_policy.pt is results_nl/A_s42/final_policy.pt: the policy after update 244 (999,424 training hands).
"""
from holdem_mappo.policy import MappoTeam


def load(entry_dir):
    return MappoTeam(entry_dir / "final_policy.pt")
