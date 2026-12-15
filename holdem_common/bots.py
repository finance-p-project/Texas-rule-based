"""Fixed reference opponents for validation and as tournament baselines. They never share cards."""
from .engine import FOLD, CALL, RAISE
from .hand_rank import strength


class RandomBot:
    """Uniform over the legal actions."""
    share = False

    def act(self, obs, legal, rng):
        return rng.choice([a for a in range(4) if legal[a]])


class StationBot:
    """Calling station: always checks or calls, including all-ins."""
    share = False

    def act(self, obs, legal, rng):
        return CALL


class TightBot:
    """Plays few hands, raises the strong ones. Deterministic.

    Uses the coarse 0..4 hand strength of hand_rank.strength (own cards and board only).
    """
    share = False

    def act(self, obs, legal, rng):
        s = strength(list(obs["hole"]), list(obs["board"]))
        owe = obs["to_call"]
        big = owe > 10 * 2  # more than 10 BB to continue
        if s == 4 or (s == 3 and obs["street"] > 0):
            return RAISE if legal[RAISE] else CALL
        if s == 3 or (s == 2 and obs["street"] > 0):
            return CALL if not big or owe == 0 else FOLD
        return CALL if owe == 0 else FOLD


BOTS = {"random": RandomBot, "tight": TightBot, "station": StationBot}
