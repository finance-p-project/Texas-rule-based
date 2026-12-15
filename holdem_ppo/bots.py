"""Fixed rule-based opponents used in warm-up, the opponent pool and evaluation."""
from holdem_marl import FOLD, CALL, RAISE
from .features import hand_features, preflop

BOT_NAMES = ("random", "tight", "station")


def _fit(want, mask):
    """Fall back to check/call when the wanted action is not legal."""
    return want if mask[want] else CALL


def bot_action(name, table, rng):
    pid = table.to_act
    mask = table.mask()
    if name == "random":
        legal = [a for a in (FOLD, CALL, RAISE) if mask[a]]
        return legal[int(rng.integers(len(legal)))]
    if name == "station":
        return CALL
    if name == "tight":
        if table.street == 0:
            pct = preflop(table.holes[pid])[2]  # share of hands this one beats or ties
            want = RAISE if pct >= 0.88 else CALL if pct >= 0.65 else FOLD
        else:
            f = hand_features(table, pid)
            cat = int(f[2:11].argmax())
            improves, flush_draw, oesd = f[14] > 0, f[11] > 0, f[12] > 0
            if cat >= 3 or (cat == 2 and improves):
                want = RAISE
            elif (cat >= 1 and improves) or flush_draw or oesd:
                want = CALL
            else:
                want = FOLD
        return _fit(want, mask)
    raise ValueError(name)
