from collections import Counter

def straight_top(ranks):
    ranks = set(ranks)
    if 14 in ranks:
        ranks.add(1)
    for top in range(14, 4, -1):
        if all(r in ranks for r in range(top - 4, top + 1)):
            return top
    return 0


def rank_hand(cards):
    """Comparable tuples, for 5-7 unique cards. Higher tuple wins."""
    ranks = [c // 4 + 2 for c in cards]
    counts = Counter(ranks)
    suits = [[c // 4 + 2 for c in cards if c % 4 == s] for s in range(4)]
    flushes = [sorted(s, reverse=True) for s in suits if len(s) >= 5]
    sf = max((straight_top(s) for s in flushes), default=0)
    if sf:
        return (8, sf)
    desc = sorted(counts, reverse=True)
    quads = [r for r in desc if counts[r] == 4]
    trips = [r for r in desc if counts[r] >= 3]
    pairs = [r for r in desc if counts[r] >= 2]
    if quads:
        return (7, quads[0], max(r for r in desc if r != quads[0]))
    if trips and any(r != trips[0] for r in pairs):
        return (6, trips[0], max(r for r in pairs if r != trips[0]))
    if flushes:
        return (5, *max(s[:5] for s in flushes))
    top = straight_top(desc)
    if top:
        return (4, top)
    if trips:
        return (3, trips[0], *[r for r in desc if r != trips[0]][:2])
    if len(pairs) >= 2:
        return (2, *pairs[:2], max(r for r in desc if r not in pairs[:2]))
    if pairs:
        return (1, pairs[0], *[r for r in desc if r != pairs[0]][:3])
    return (0, *desc[:5])


def strength(hole, board):
    """Coarse observable state feature (not actual winning probability)."""
    hi, lo = sorted([c // 4 + 2 for c in hole], reverse=True)
    if not board:
        if hi == lo:
            return 4 if hi >= 10 else 3 if hi >= 6 else 2
        suited = hole[0] % 4 == hole[1] % 4
        score = hi + lo + 2 * suited + (2 if hi - lo <= 2 else 0)
        return 4 if score >= 26 else 3 if score >= 22 else 2 if score >= 18 else 1 if score >= 14 else 0
    rank = rank_hand(hole + board)
    category = rank[0]
    if category >= 4:
        return 4
    if category >= 2:
        return 3
    if category == 1:
        return 2 if rank[1] >= 10 or rank[1] in (hi, lo) else 1
    cards = hole + board
    flush_draw = max(Counter(c % 4 for c in cards).values()) == 4
    ranks = {c // 4 + 2 for c in cards}
    if 14 in ranks:
        ranks.add(1)
    straight_draw = any(len(ranks & set(range(t-4, t+1))) == 4 for t in range(5, 15))
    if len(board) < 5 and (flush_draw or straight_draw):
        return 1
    return 0


