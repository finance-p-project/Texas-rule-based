"""Engine tests for the cases listed in docs/common_match_rules.md (section 9).

    python -m holdem_common.test_engine
"""
import itertools
import random
from collections import Counter

from .bots import BOTS, RandomBot, StationBot
from .engine import (ALLIN, BB, CALL, FOLD, MATES, MEMBER, RAISE, SB, START, TEAM, Deal, Hand, new_deal,
                     play_hand, pot_raise_cost)
from .hand_rank import rank_hand
from .match import duplicate_match, league


def card(rank, suit):
    return (rank - 2) * 4 + suit


def rank5(cards):
    """Independent five-card ranker, used to cross-check rank_hand by brute force."""
    ranks = sorted((c // 4 + 2 for c in cards), reverse=True)
    flush = len({c % 4 for c in cards}) == 1
    uniq = sorted(set(ranks), reverse=True)
    top = 0
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            top = uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:
            top = 5
    groups = sorted(Counter(ranks).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [n for _, n in groups]
    by_group = [r for r, _ in groups]
    if flush and top:
        return (8, top)
    if shape == [4, 1]:
        return (7, *by_group)
    if shape == [3, 2]:
        return (6, *by_group)
    if flush:
        return (5, *ranks)
    if top:
        return (4, top)
    if shape == [3, 1, 1]:
        return (3, *by_group)
    if shape == [2, 2, 1]:
        return (2, *by_group)
    if shape == [2, 1, 1, 1]:
        return (1, *by_group)
    return (0, *ranks)


def ordered_deal(holes=None, board=None):
    """Deal with seating 0..5 (button 0, SB 1, BB 2, first to act preflop 3) and chosen cards."""
    used = set(board or ()) | {c for h in (holes or {}).values() for c in h}
    free = [c for c in range(52) if c not in used]
    full_holes = []
    for p in range(6):
        full_holes.append(tuple(holes[p]) if holes and p in holes else (free.pop(), free.pop()))
    return Deal(full_holes, board or [free.pop() for _ in range(5)], range(6))


def to_flop_by_limping():
    hand = Hand(ordered_deal())
    while hand.street == 0:
        hand.step(CALL)
    return hand


def test_hand_ranking():
    rng = random.Random(7)
    for _ in range(4000):
        cards = rng.sample(range(52), 7)
        assert rank_hand(cards) == max(rank5(c) for c in itertools.combinations(cards, 5)), cards
    return "hand ranking matches a brute-force ranker on 4000 seven-card hands"


def test_random_games():
    rng, deal_rng = random.Random(1), random.Random(2)
    seen_positions = [set() for _ in range(6)]
    counts = Counter()
    for _ in range(20000):
        deal = new_deal(deal_rng)
        hand = Hand(deal, share=(rng.random() < 0.5, rng.random() < 0.5))
        all_in_seen = False
        while not hand.done:
            obs = hand.observe()
            p = obs["player"]
            legal = obs["legal"]
            assert p == hand.to_act and obs["team"] == TEAM[p] == p // 3 and obs["member"] == MEMBER[p] == p % 3
            assert obs["order"][obs["position"]] == p and obs["button"] == deal.order[0]
            seen_positions[p].add(obs["position"])
            assert obs["hole"] == deal.holes[p] and obs["board"] == deal.board[:(0, 3, 4, 5)[obs["street"]]]
            assert obs["pot"] == sum(obs["total_bet"]) == 6 * START - sum(obs["stack"])
            assert all(s + t == START for s, t in zip(obs["stack"], obs["total_bet"]))
            assert obs["to_call"] == obs["bet"] - obs["street_bet"][p] <= obs["stack"][p]
            assert obs["raise_cost"] == pot_raise_cost(obs["pot"], obs["to_call"])
            assert not obs["folded"][p] and obs["stack"][p] > 0
            assert legal[CALL] and legal[FOLD] == (obs["to_call"] > 0)
            assert legal[RAISE] <= legal[ALLIN]
            if legal[RAISE]:
                assert obs["raise_cost"] < obs["stack"][p]
                # A pot raise always meets the minimum raise.
                assert obs["raise_cost"] - obs["to_call"] >= obs["last_raise"]
            if obs["to_call"] == obs["stack"][p] or all_in_seen:
                assert legal == (True, True, False, False)  # after an all-in: fold or call only
            assert (obs["mate_holes"] is not None) == hand.share[TEAM[p]]
            a = rng.choice([a for a in range(4) if legal[a]])
            counts[a] += 1
            all_in_seen |= a == ALLIN
            street = hand.street
            hand.step(a)
            if all_in_seen and not hand.done:
                assert hand.street == street  # no betting on later streets once someone is all-in
        r = hand.result()
        assert r["done"] and len(r["profit"]) == 6
        assert abs(sum(r["profit"])) < 1e-9 and min(r["profit"]) >= -START
        assert all(not r["folded"][w] and r["profit"][w] >= 0 for w in r["winners"])
        assert r["showdown"] == (sum(not f for f in r["folded"]) > 1)
        assert len(r["board"]) == 5 if r["showdown"] else len(r["board"]) in (0, 3, 4, 5)
        for p in range(6):
            assert r["profit"][p] == -hand.total_bet[p] or p in r["winners"]
    assert all(s == set(range(6)) for s in seen_positions)
    assert all(counts[a] > 0 for a in range(4))
    return "20000 random hands: chips conserved, masks and observations consistent"


def test_turn_order():
    # Seating 0..5: button 0, SB 1, BB 2. Preflop starts left of the BB, later streets at the SB.
    hand = Hand(ordered_deal())
    assert hand.total_bet == [0, SB, BB, 0, 0, 0]
    seen = []
    while hand.street == 0:
        seen.append(hand.to_act)
        hand.step(CALL)
    assert seen == [3, 4, 5, 0, 1, 2]                    # the BB acts last and may still raise
    seen = []
    while hand.street == 1:
        seen.append(hand.to_act)
        hand.step(CALL)
    assert seen == [1, 2, 3, 4, 5, 0]
    # A raise reopens the action for everyone else, and folded players are skipped.
    hand = Hand(ordered_deal())
    seen = []
    for a in (CALL, FOLD, RAISE, CALL, FOLD, CALL, CALL):
        seen.append(hand.to_act)
        hand.step(a)
    assert seen == [3, 4, 5, 0, 1, 2, 3] and hand.street == 1 and hand.to_act == 2
    # Player 5 raises with P = 5 (blinds 3 + one call 2) and c = 2: pays 9. Three players then put in 9 each.
    assert hand.history[2] == (5, 0, RAISE, 9) and hand.pot == SB + 4 * 9
    return "turn order: preflop from the left of the BB, later streets from the SB, raises reopen"


def test_pot_raise_amounts():
    # Preflop, first to act: P = 3 (blinds), c = 2 -> pays 7.
    hand = Hand(ordered_deal())
    obs = hand.observe()
    assert (obs["player"], obs["pot"], obs["to_call"], obs["raise_cost"]) == (3, 3, 2, 7)
    hand.step(RAISE)
    assert hand.total_bet[3] == 7 and hand.bet == 7 and hand.last_raise == 5 and hand.last_aggressor == 3
    # Pot 20, nobody has bet: P = 20, c = 0 -> pays 20.
    hand = to_flop_by_limping()
    hand.pot = 20
    p = hand.to_act
    assert hand.observe()["raise_cost"] == 20
    hand.step(RAISE)
    assert hand.street_bet[p] == 20 and hand.bet == 20
    # Pot was 20 and an opponent bet 10: P = 30, c = 10 -> pays 50 (call 10, raise by the pot of 40).
    hand = to_flop_by_limping()
    p, q = hand.to_act, hand.order[2]
    hand.pot, hand.bet, hand.street_bet[q] = 30, 10, 10
    obs = hand.observe()
    assert (obs["to_call"], obs["raise_cost"]) == (10, 50)
    hand.step(RAISE)
    assert hand.street_bet[p] == 50 and hand.bet == 50 and hand.last_raise == 40
    assert [pot_raise_cost(*x) for x in ((3, 2), (20, 0), (30, 10))] == [7, 20, 50]
    return "pot raise pays P + 2c in the three cases of the rules table"


def test_masks():
    # Nothing to call: no fold.
    assert to_flop_by_limping().legal() == (False, True, True, True)
    # Something to call, less than the stack.
    hand = Hand(ordered_deal())
    assert hand.legal() == (True, True, True, True)
    # Facing an all-in: call and all-in would be the same, so only call is offered.
    hand.step(ALLIN)
    assert hand.observe()["to_call"] == START and hand.legal() == (True, True, False, False)
    # Pot raise that would take the whole stack: raise and all-in would be the same, so only all-in.
    hand = Hand(ordered_deal())
    while hand.legal()[RAISE]:
        hand.step(RAISE)
    obs = hand.observe()
    assert obs["raise_cost"] >= obs["stack"][obs["player"]] > obs["to_call"]
    assert hand.legal() == (True, True, False, True)
    # Illegal actions are rejected.
    hand = to_flop_by_limping()
    try:
        hand.step(FOLD)
        raise AssertionError("fold with nothing to call must be rejected")
    except ValueError:
        pass
    return "action masks: free check, normal bet, facing all-in, raise/all-in overlap"


def test_all_in():
    # All-in, one caller, the rest fold: no more betting, the whole board is dealt.
    hand = Hand(ordered_deal())
    hand.step(ALLIN)              # player 3
    hand.step(CALL)               # player 4 calls with every chip
    for _ in range(4):
        assert hand.legal() == (True, True, False, False)
        hand.step(FOLD)           # players 5, 0, 1 (SB), 2 (BB)
    r = hand.result()
    assert r["done"] and r["showdown"] and len(r["board"]) == 5
    assert all(h[1] == 0 for h in r["history"]) and hand.pot == 2 * START + SB + BB
    assert r["profit"][1] == -SB and r["profit"][2] == -BB and r["profit"][5] == r["profit"][0] == 0
    # All-in and everyone folds: the uncalled bet comes back with the blinds, no showdown.
    hand = Hand(ordered_deal())
    hand.step(ALLIN)
    while not hand.done:
        hand.step(FOLD)
    r = hand.result()
    assert not r["showdown"] and r["board"] == () and r["winners"] == (3,)
    assert r["profit"] == (0.0, -1.0, -2.0, 3.0, 0.0, 0.0)
    return "all-in: fold or call only, then the board runs out with no betting"


def test_showdown_and_split():
    # Aces beat kings on a dry board.
    board = [card(2, 0), card(7, 1), card(9, 2), card(11, 3), card(4, 0)]
    deal = ordered_deal({3: (card(14, 0), card(14, 1)), 4: (card(13, 0), card(13, 1))}, board)
    hand = Hand(deal)
    hand.step(ALLIN)
    hand.step(CALL)
    while not hand.done:
        hand.step(FOLD)
    assert hand.winners == (3,) and hand.profit[3] == START + SB + BB and hand.profit[4] == -START
    # Royal flush on the board: three players tie and split 301 chips exactly, fractions allowed.
    board = [card(r, 0) for r in (14, 13, 12, 11, 10)]
    hand = Hand(ordered_deal(board=board))
    hand.step(ALLIN)              # 3
    hand.step(CALL)               # 4
    hand.step(FOLD)               # 5
    hand.step(FOLD)               # 0
    hand.step(FOLD)               # 1 (SB)
    hand.step(CALL)               # 2 (BB)
    r = hand.result()
    assert r["winners"] == (2, 3, 4) and hand.pot == 301
    assert all(abs(r["profit"][p] - (301 / 3 - START)) < 1e-12 for p in (2, 3, 4))
    assert r["profit"][1] == -SB and abs(sum(r["profit"])) < 1e-9
    return "showdown winner and exact fractional split of an odd pot"


def test_information():
    base = ordered_deal()
    holes = list(base.holes)

    def obs_of(h, share, fold_mate=False):
        hand = Hand(Deal(h, base.board, base.order), share=(share, share))
        hand.step(CALL)                                  # player 3
        hand.step(FOLD if fold_mate else CALL)           # player 4, teammate of 3 and 5
        return hand.observe()                            # player 5

    swapped_opp = holes[:]
    swapped_opp[0], swapped_opp[1] = holes[1], holes[0]  # opponents of player 5
    swapped_mate = holes[:]
    swapped_mate[3], swapped_mate[4] = holes[4], holes[3]  # teammates of player 5
    for share in (False, True):
        assert obs_of(holes, share) == obs_of(swapped_opp, share)  # opponents' cards never leak
    assert obs_of(holes, False) == obs_of(swapped_mate, False)     # non-sharing: teammates' cards hidden
    assert obs_of(holes, False)["mate_holes"] is None
    shared = obs_of(holes, True)
    assert shared["mate_holes"] == {3: holes[3], 4: holes[4]} and shared != obs_of(swapped_mate, True)
    assert obs_of(holes, True, fold_mate=True)["mate_holes"][4] == holes[4]  # still visible after the fold
    # Sharing is per team.
    hand = Hand(base, share=(False, True))
    assert hand.observe(0)["mate_holes"] is None and set(hand.observe(3)["mate_holes"]) == set(MATES[3])
    # The public result carries no hole cards; the training-only path does.
    hand = Hand(base)
    while not hand.done:
        hand.step(CALL)
    assert "holes" not in hand.result() and hand.all_holes() == base.holes
    return "teammates' cards only for sharing teams (also after a fold), opponents' cards never"


def test_policy_contract():
    class Probe(StationBot):
        def __init__(self):
            self.begun, self.ended, self.members = 0, [], set()

        def begin_hand(self):
            self.begun += 1

        def act(self, obs, legal, rng):
            self.members.add((obs["player"], obs["member"]))
            return CALL

        def end_hand(self, team, result):
            self.ended.append((team, result))

    a, b = Probe(), Probe()
    deal_rng = random.Random(3)
    for _ in range(50):
        play_hand((a, b), new_deal(deal_rng), (random.Random(0), random.Random(1)))
    assert a.begun == b.begun == 50 and len(a.ended) == len(b.ended) == 50
    assert a.members == {(0, 0), (1, 1), (2, 2)} and b.members == {(3, 0), (4, 1), (5, 2)}
    team, result = b.ended[-1]
    assert team == 1 and result["done"] and len(result["profit"]) == 6
    return "policy hooks: begin_hand, end_hand with every player's profit, fixed member numbers"


def test_matches():
    bots = {n: cls() for n, cls in BOTS.items()}
    r1 = duplicate_match(bots["random"], bots["tight"], 300, 1000)
    r2 = duplicate_match(RandomBot(), BOTS["tight"](), 300, 1000)
    assert r1 == r2                                                  # same seed, same result
    assert duplicate_match(bots["random"], bots["tight"], 300, 1001) != r1
    assert duplicate_match(StationBot(), StationBot(), 200, 5)["bb100"] == 0.0  # swapped teams cancel exactly
    res = league(bots, 200, 1000, timing=True)
    for x in bots:
        for y in bots:
            if x != y:
                assert res["table"][x][y]["bb100"] == -res["table"][y][x]["bb100"]
    assert abs(sum(res["score"].values())) < 1e-9 and set(res["act_ms"]) == set(bots)
    return "duplicate match is reproducible and antisymmetric"


def test_match_statistics():
    # Recompute the paired mean and the 95% half-width in a separate loop (Welford's running variance).
    n, seed = 256, 1000
    a, b = RandomBot(), BOTS["tight"]()
    deal_rng = random.Random(seed)
    rng_a, rng_b = random.Random(seed * 1_000_003 + 1), random.Random(seed * 1_000_003 + 2)
    mean = m2 = 0.0
    for k in range(1, n + 1):
        deal = new_deal(deal_rng)
        first = play_hand((a, b), deal, (rng_a, rng_b))["profit"]
        second = play_hand((b, a), deal, (rng_b, rng_a))["profit"]
        x = (sum(first[:3]) + sum(second[3:])) / 2     # one paired sample per deal, in chips
        delta = x - mean
        mean += delta / k
        m2 += delta * (x - mean)
    half = 1.96 * (m2 / (n - 1) / n) ** 0.5
    r = duplicate_match(RandomBot(), BOTS["tight"](), n, seed)
    assert r["deals"] == n and abs(r["bb100"] - mean * 100 / BB) < 1e-9 and abs(r["ci95"] - half * 100 / BB) < 1e-9
    assert r["ci95"] > 0
    # An interval needs at least two deals.
    for bad in (0, 1, -5, 2.0, True):
        try:
            duplicate_match(StationBot(), StationBot(), bad, seed)
            raise AssertionError(f"n_deals={bad!r} must be rejected")
        except ValueError:
            pass
    assert duplicate_match(StationBot(), StationBot(), 2, seed)["deals"] == 2
    return "match statistics: paired mean and 95% half-width match an independent calculation"


def main():
    tests = [test_hand_ranking, test_random_games, test_turn_order, test_pot_raise_amounts, test_masks, test_all_in,
             test_showdown_and_split, test_information, test_policy_contract, test_matches, test_match_statistics]
    for t in tests:
        print("ok  ", t())
    print(f"PASS: {len(tests)} tests")


if __name__ == "__main__":
    main()
