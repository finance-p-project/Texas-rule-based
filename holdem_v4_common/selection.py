"""Merged PR11 selection rule; no confidence-interval based tie breaking."""
import math

def select_representative(scores):
    if not scores:
        raise ValueError("No league scores")
    for row in scores.values():
        if not all(math.isfinite(row[k]) for k in ("internal_bb100", "bot_bb100")):
            raise ValueError("Non-finite selection score")
    first=max(row["internal_bb100"] for row in scores.values())
    tied=sorted(m for m,row in scores.items() if row["internal_bb100"]==first)
    # Stable alphabetical fallback only when both primary and secondary are exactly equal.
    chosen=max(tied,key=lambda m:scores[m]["bot_bb100"])
    return chosen,tied
