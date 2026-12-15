"""Step-wise 6-max fixed-limit Hold'em table.

Same rules and the same use of the deck RNG as holdem_marl.play_hand, but driven
one decision at a time (new_hand / to_act / legal / step), so many tables can be
advanced in lockstep and their decisions batched through a network.
"""
from holdem_marl import rank_hand, SB, BB, START, FOLD, CALL, RAISE

# Semantic action kinds, used for observation history and logs (policy output stays 3 actions).
K_FOLD, K_CHECK, K_CALL, K_BET, K_RAISE = range(5)
KIND_NAMES = ("fold", "check", "call", "bet", "raise")
BOARD_COUNT = (0, 3, 4, 5)


class Table:
    def __init__(self, deck_rng):
        self.deck_rng = deck_rng
        self.done = True
        self.to_act = None

    # ----- hand lifecycle -------------------------------------------------
    def new_hand(self):
        rng = self.deck_rng
        seats = list(range(6))
        rng.shuffle(seats)  # seats[position] = pid; button = position 0
        deck = list(range(52))
        rng.shuffle(deck)
        self.seats = seats
        self.position = [0] * 6
        for pos, pid in enumerate(seats):
            self.position[pid] = pos
        self.holes = [deck[2 * p:2 * p + 2] for p in range(6)]
        self.full_board = deck[12:17]
        self.active = set(range(6))
        self.paid = [0] * 6
        self.sb, self.bb = seats[1], seats[2]
        self.paid[self.sb], self.paid[self.bb] = SB, BB
        self.street = -1
        self.kinds = [[[0] * 5 for _ in range(6)] for _ in range(4)]  # street x pid x kind
        self.aggressor = [None] * 4
        self.profit = None
        self.done = False
        self.to_act = None
        self.cache = {}  # per-hand feature cache, filled by features.py
        self._next_street()

    def _next_street(self):
        self.street += 1
        s = self.street
        if s == 4 or len(self.active) <= 1:
            self._finish()
            return
        self.board = self.full_board[:BOARD_COUNT[s]]
        self.amount = 2 if s < 2 else 4
        self.street_paid = [0] * 6
        if s == 0:
            self.street_paid[self.sb], self.street_paid[self.bb] = SB, BB
        self.bet = BB if s == 0 else 0
        self.raises = 0
        start = 3 if s == 0 else 1
        self.order = self.seats[start:] + self.seats[:start]
        self.pending = self.active.copy()
        self.i = 0
        self._advance()

    def _advance(self):
        while self.pending and len(self.active) > 1:
            pid = self.order[self.i % 6]
            self.i += 1
            if pid in self.pending:
                self.to_act = pid
                return
        if len(self.active) > 1:
            assert len({self.street_paid[p] for p in self.active}) == 1, "Unmatched round"
        self._next_street()

    def _finish(self):
        if len(self.active) == 1:
            winners = list(self.active)
        else:
            scores = {p: rank_hand(self.holes[p] + self.full_board) for p in self.active}
            best = max(scores.values())
            winners = [p for p in self.active if scores[p] == best]
        pot = sum(self.paid)
        profit = [-float(x) for x in self.paid]
        for p in winners:
            profit[p] += pot / len(winners)
        assert abs(sum(profit)) < 1e-8, "Chip conservation failed"
        self.profit = profit
        self.winners = winners
        self.done = True
        self.to_act = None

    # ----- decisions -------------------------------------------------------
    def owe(self, pid=None):
        pid = self.to_act if pid is None else pid
        return self.bet - self.street_paid[pid]

    def legal(self):
        """Legal actions in the same order holdem_marl uses (matters for rng.choice)."""
        legal = [CALL]
        if self.owe() > 0:
            legal.append(FOLD)
        if self.raises < 3:
            legal.append(RAISE)
        return legal

    def mask(self):
        m = [False, True, self.raises < 3]
        m[FOLD] = self.owe() > 0
        return m

    def step(self, action):
        pid = self.to_act
        assert pid is not None and not self.done
        owe = self.owe(pid)
        s = self.street
        if action == FOLD:
            assert owe > 0, "Fold is masked when checking is free"
            kind = K_FOLD
            self.pending.remove(pid)
            self.active.remove(pid)
        elif action == CALL:
            kind = K_CALL if owe else K_CHECK
            self.pending.remove(pid)
            self.paid[pid] += owe
            self.street_paid[pid] += owe
        elif action == RAISE:
            assert self.raises < 3, "Raise cap reached"
            kind = K_RAISE if self.bet else K_BET
            self.pending.remove(pid)
            # In an unopened street this is the opening bet; it does not use up a raise.
            if self.bet:
                self.raises += 1
            self.bet += self.amount
            contribution = self.bet - self.street_paid[pid]
            self.paid[pid] += contribution
            self.street_paid[pid] += contribution
            self.pending = self.active - {pid}
            self.aggressor[s] = pid
        else:
            raise ValueError(f"Unknown action {action}")
        assert self.paid[pid] <= START, "Unexpected all-in in fixed-limit design"
        self.kinds[s][pid][kind] += 1
        self.last_kind = kind
        self.to_act = None
        self._advance()
        return self.done
