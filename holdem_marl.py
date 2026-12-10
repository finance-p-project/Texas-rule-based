"""Six-player team Hold'em research simulator (Python 3.10+, standard library).
No real money, network connections or online game automation.
A: three independent Monte Carlo control learners, individual chip reward.
B: one central Monte Carlo control policy, team reward / 3, controls three seats.
--mode private: central policy may share private cards in this artificial team game.
--mode public: central policy receives only the acting player's cards + public data.
Fixed-limit betting (1/2 blinds, 2/4 bets, three raises/street, reset 100 chips/hand).
"""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

FOLD, CALL, RAISE = range(3)
NAMES = ("fold", "check_call", "raise")
A, B = (0, 1, 2), (3, 4, 5)
SB, BB, START = 1, 2, 100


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


class Learner:
    def __init__(self):
        self.q = {}
        self.visits = Counter()

    def action(self, state, legal, epsilon, rng):
        if rng.random() < epsilon:
            return rng.choice(legal)
        q = [self.q.get((state, a), 0.0) for a in legal]
        best = max(q)
        return rng.choice([a for a, v in zip(legal, q) if v == best])

    def update(self, history, reward):
        # Every-visit episodic Monte Carlo control, gamma=1.
        for key in history:
            self.visits[key] += 1
            old = self.q.get(key, 0.0)
            alpha = max(0.015, 0.25 / math.sqrt(self.visits[key]))
            self.q[key] = old + alpha * (reward - old)

    def export(self):
        return [{"state": list(s), "action": NAMES[a], "q": q,
                 "visits": self.visits[(s, a)]}
                for (s, a), q in self.q.items()]


def observation(pid, street, board, holes, active, street_paid,
                bet, pot, pending, order, mode):
    own = strength(holes[pid], board)
    owe = bet - street_paid[pid]
    pressure = 0 if not owe else (1 if owe / max(pot, 1) < 0.25 else 2)
    remaining = len(active)
    crowd = 0 if remaining == 2 else 1 if remaining <= 4 else 2
    late = int(sum(p in pending for p in order[order.index(pid)+1:]) <= 1)
    teammates = [p for p in active if p != pid and (p < 3) == (pid < 3)]
    # Even A knows publicly visible active teammates; hidden card sharing is B-only.
    state = (street, own, pressure, crowd, late, len(teammates))
    if pid >= 3 and mode == "private":
        others = [strength(holes[p], board) for p in teammates]
        strongest = max(others, default=-1)
        # Coarse teammate advantage; the central policy can coordinate bet/fold decisions.
        relative = 0 if strongest < 0 else 1 if strongest < own else 2 if strongest == own else 3
        team_strength = 0 if strongest < 0 else 1 if strongest <= 1 else 2 if strongest <= 3 else 3
        state += (relative, team_strength)
    return state


def play_hand(models, deck_rng, action_rng, epsilon, mode, train=False, *, encode_observation=None, on_result=None):
    seat_models = models if len(models) == 6 else [*models, models[3], models[3]]
    seats = list(range(6))
    deck_rng.shuffle(seats)  # uniform seating, fixed button index 0
    deck = list(range(52))
    deck_rng.shuffle(deck)
    holes = [deck[2*p:2*p+2] for p in range(6)]
    full_board = deck[12:17]
    active = set(range(6))
    paid = [0] * 6
    history = [[] for _ in range(6)]
    actions = [Counter(), Counter()]
    sb, bb = seats[1], seats[2]
    paid[sb], paid[bb] = SB, BB

    for street, count in enumerate((0, 3, 4, 5)):
        if len(active) <= 1:
            break
        board = full_board[:count]
        amount = 2 if street < 2 else 4
        street_paid = [0] * 6
        last_actions = [None] * 6
        if street == 0:
            street_paid[sb], street_paid[bb] = SB, BB
        bet = BB if street == 0 else 0
        raises = 0
        start = 3 if street == 0 else 1
        order = seats[start:] + seats[:start]
        pending = active.copy()
        i = 0
        while pending and len(active) > 1:
            pid = order[i % 6]
            i += 1
            if pid not in pending:
                continue
            owe = bet - street_paid[pid]
            legal = [CALL]  # check if owe==0, otherwise call
            if owe > 0:
                legal.append(FOLD)
            if raises < 3:
                legal.append(RAISE)
            if encode_observation is None:
                state = observation(pid, street, board, holes, active, street_paid, bet, sum(paid), pending, order, mode)
            else:
                state = encode_observation(pid, street, board, holes, active, street_paid, paid, bet, raises, order, last_actions, legal)
            model = seat_models[pid]
            action = model.action(state, legal, epsilon, action_rng)
            history[pid].append((state, action))
            last_actions[pid] = action
            actions[pid >= 3][action] += 1
            pending.remove(pid)
            if action == FOLD:
                active.remove(pid)
            elif action == CALL:
                paid[pid] += owe
                street_paid[pid] += owe
            else:
                # In an unopened street this is the opening bet; it does not use up a raise.
                if bet:
                    raises += 1
                bet += amount
                contribution = bet - street_paid[pid]
                paid[pid] += contribution
                street_paid[pid] += contribution
                pending = active - {pid}
            assert paid[pid] <= START, "Unexpected all-in in fixed-limit design"
        if len(active) > 1:
            assert len({street_paid[p] for p in active}) == 1, "Unmatched round"

    if len(active) == 1:
        winners = list(active)
    else:
        scores = {p: rank_hand(holes[p] + full_board) for p in active}
        best = max(scores.values())
        winners = [p for p in active if scores[p] == best]
    pot = sum(paid)
    profit = [-float(x) for x in paid]
    for p in winners:
        profit[p] += pot / len(winners)
    assert abs(sum(profit)) < 1e-8, "Chip conservation failed"
    team_b = sum(profit[p] for p in B)
    if train:
        for p in A:
            models[p].update(history[p], profit[p] / BB)
        # One central model, shared reward; receipts from all three seats.
        models[3].update([item for p in B for item in history[p]], team_b / (3 * BB))
    if on_result is not None:
        on_result(history, profit)
    return team_b, actions, pot


def summarize(values):
    # Profit is measured per TEAM per hand; zero-sum, A = -B.
    m = mean(values)
    se = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0
    return {
        "A_total_chips": round(-sum(values), 4),
        "B_total_chips": round(sum(values), 4),
        "A_bb_per_100": round(-m / BB * 100, 4),
        "B_bb_per_100": round(m / BB * 100, 4),
        "B_ci95_lower_bb_per_100": round((m - 1.96 * se) / BB * 100, 4),
        "B_ci95_upper_bb_per_100": round((m + 1.96 * se) / BB * 100, 4),
        "B_positive_hand_fraction": round(sum(v > 0 for v in values) / len(values), 6),
        "A_positive_hand_fraction": round(sum(v < 0 for v in values) / len(values), 6),
        "tie_hand_fraction": round(sum(abs(v) < 1e-9 for v in values) / len(values), 6),
    }


def evaluate(models, n, seed, mode, epsilon=0.0):
    dr, ar = random.Random(seed), random.Random(seed + 1)
    values, action_counts = [], [Counter(), Counter()]
    for _ in range(n):
        b, actions, _ = play_hand(models, dr, ar, epsilon, mode)
        values.append(b)
        for i in range(2):
            action_counts[i].update(actions[i])
    result = summarize(values)
    for i, name in enumerate(("A", "B")):
        total = sum(action_counts[i].values())
        for j, action in enumerate(NAMES):
            result[f"{name}_{action}_rate"] = round(action_counts[i][j] / total, 6)
    return result, values


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(mode, seed, n_train, n_eval, out, export):
    models = [Learner() for _ in range(4)]
    dr, ar = random.Random(seed), random.Random(seed + 100)
    # Same evaluation deck stream for the two modes; disjoint from training.
    ev_seed = seed + 1_000_000
    baseline, _ = evaluate(models, n_eval, ev_seed, mode, epsilon=1)
    values, curve = [], []
    block = max(1, n_train // 10)
    for h in range(1, n_train + 1):
        epsilon = max(0.05, 0.45 * (1 - h / n_train))
        b, _, _ = play_hand(models, dr, ar, epsilon, mode, train=True)
        values.append(b)
        if h % block == 0 or h == n_train:
            stats = summarize(values)
            curve.append({"mode": mode, "seed": seed, "training_hands": h, "epsilon": round(epsilon, 4),
                          "A_cumulative_chips": round(-sum(values), 4),
                          "B_cumulative_chips": round(sum(values), 4),
                          "B_recent_bb_per_100": summarize(values[-block:])["B_bb_per_100"]})
            print(f"[{mode} seed={seed}] {h:,}/{n_train:,} hands | "
                  f"B recent BB/100: {curve[-1]['B_recent_bb_per_100']:+.2f}", flush=True)
    before_states = [len(m.q) for m in models]
    result, ev_values = evaluate(models, n_eval, ev_seed, mode)
    assert before_states == [len(m.q) for m in models], "Evaluation must not learn"
    a_vs_random, _ = evaluate(models[:3] + [Learner()], n_eval, ev_seed, mode)
    b_vs_random, _ = evaluate([Learner(), Learner(), Learner(), models[3]], n_eval, ev_seed, mode)
    tag = f"{mode}_{seed}"
    save_csv(out / f"learning_{tag}.csv", curve)
    running = 0
    rows = []
    for i, b in enumerate(ev_values, 1):
        running += b
        rows.append({"hand": i, "A_profit": -b, "B_profit": b,
                     "A_cumulative": -running, "B_cumulative": running})
    save_csv(out / f"evaluation_{tag}.csv", rows)
    if export:
        with (out / f"policies_{tag}.json").open("w", encoding="utf-8") as f:
            json.dump({name: model.export() for name, model in
                       zip(("A1", "A2", "A3", "B_central"), models)}, f, ensure_ascii=False)
    results = []
    for label, metrics in (("random_vs_random", baseline), ("trained_vs_trained", result),
                           ("A_trained_vs_B_random", a_vs_random), ("A_random_vs_B_trained", b_vs_random)):
        results.append({"mode": mode, "seed": seed, "matchup": label,
                        "training_hands": n_train, "evaluation_hands": n_eval, **metrics})
    print(f"EVAL {tag}: A {result['A_bb_per_100']:+.2f}, B {result['B_bb_per_100']:+.2f} BB/100", flush=True)
    return results


def self_test():
    def card(rank, suit):
        return (rank - 2) * 4 + suit
    assert rank_hand([card(x, 0) for x in (10, 11, 12, 13, 14)]) == (8, 14)
    assert rank_hand([card(x, 0) for x in (14, 2, 3, 4, 5)]) == (8, 5)
    assert rank_hand([card(7, i) for i in range(4)] + [card(14, 1)]) == (7, 7, 14)
    assert rank_hand([card(12, i) for i in range(3)] + [card(8, i) for i in range(3)] + [card(2, 0)]) == (6, 12, 8)
    # Compare direct evaluator with 5-card combination enumeration.
    from itertools import combinations
    rng = random.Random(501)
    for _ in range(2000):
        cards = rng.sample(range(52), 7)
        assert rank_hand(cards) == max(rank_hand(list(c)) for c in combinations(cards, 5))
    for mode in ("private", "public"):
        models = [Learner() for _ in range(4)]
        for _ in range(250):
            play_hand(models, rng, rng, 1, mode, train=True)
        assert all(m.q for m in models)
        # A's state must not depend on the other players' hidden cards.
        holes = [list(range(2*p, 2*p+2)) for p in range(6)]
        args = (0, 0, [], holes, set(range(6)), [0,1,2,0,0,0], 2, 3, set(range(6)), list(range(6)), mode)
        x = observation(*args)
        holes[1], holes[4] = holes[4], holes[1]
        assert x == observation(*args)
    print("Self-test passed (ranking, observable state, game and chip conservation).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["private", "public", "both"], default="both")
    parser.add_argument("--train", type=int, default=30000, help="Training hands per mode/seed")
    parser.add_argument("--eval", type=int, default=5000, help="Frozen evaluation hands per matchup")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--out", default="holdem_results")
    parser.add_argument("--export-policies", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.train < 1 or args.eval < 2:
        parser.error("--train must be >= 1 and --eval >= 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modes = ("public", "private") if args.mode == "both" else (args.mode,)
    results = []
    for mode in modes:
        for seed in args.seeds:
            results.extend(run(mode, seed, args.train, args.eval, out, args.export_policies))
    save_csv(out / "summary.csv", results)
    print("Saved:", out.resolve())


if __name__ == "__main__":
    main()
