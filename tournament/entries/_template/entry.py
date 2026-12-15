"""Template entry. Copy this folder to entries/team<N>/ and replace load() with your own policy.

load(entry_dir) must return an object with
    act(obs, legal, rng) -> action      draw all randomness from rng (a random.Random from the engine)
    share                               True only for types B, D, E
    begin_hand()                        optional: reset per-hand state
The tournament imports this file with the repository root and this folder on sys.path, so it may import
packages merged into main (e.g. holdem_mappo) or modules placed in this folder.
"""
from holdem_common import TightBot


def load(entry_dir):
    return TightBot()  # replace: e.g. MyPolicy(entry_dir / "final_policy.pt")
