"""Common match engine: six-player 3v3 no-limit Hold'em with four actions.

Rules are fixed by docs/common_match_rules.md. Built on the V4 engine: same card encoding,
hand ranking, deck/seat shuffling and blind order. Standard library only.

Cards are ints 0..51: rank = card // 4 + 2 (2..14, ace high), suit = card % 4.
Players are 0..5 and never change: team = player // 3, member = player % 3.
Seating is shuffled every hand through `order` (order[0] = button, [1] = SB, [2] = BB).
"""
from .hand_rank import rank_hand

VERSION = "1.0.0"

START, SB, BB = 100, 1, 2
N_PLAYERS = 6
FOLD, CALL, RAISE, ALLIN = 0, 1, 2, 3
ACTION_NAMES = ("fold", "check_call", "pot_raise", "all_in")
TEAM = (0, 0, 0, 1, 1, 1)
MEMBER = (0, 1, 2, 0, 1, 2)
MATES = ((1, 2), (0, 2), (0, 1), (4, 5), (3, 5), (3, 4))
BOARD_CARDS = (0, 3, 4, 5)


def pot_raise_cost(pot, to_call):
    """Chips paid for a pot-sized raise: call first, then raise by the pot after the call."""
    return pot + 2 * to_call


class Deal:
    """Everything random about one hand: hole cards per player, the five board cards, the seating."""
    __slots__ = ("holes", "board", "order")

    def __init__(self, holes, board, order):
        self.holes = tuple(tuple(h) for h in holes)
        self.board = tuple(board)
        self.order = tuple(order)


def new_deal(rng):
    """Draw a deal from a `random.Random`. Consumes the generator exactly like the V4 engine."""
    deck = list(range(52))
    rng.shuffle(deck)
    order = list(range(N_PLAYERS))
    rng.shuffle(order)
    return Deal([deck[2 * p:2 * p + 2] for p in range(N_PLAYERS)], deck[12:17], order)


class Hand:
    """One hand as a state machine. Read `to_act`, call `observe()`, then `step(action)` until `done`.

    share: (team 0, team 1). A sharing team sees its teammates' hole cards in `observe()`.
    """

    def __init__(self, deal, share=(False, False)):
        self.deal = deal
        self.holes = deal.holes
        self.order = deal.order
        self.position = [0] * N_PLAYERS
        for i, p in enumerate(deal.order):
            self.position[p] = i
        self.share = (bool(share[0]), bool(share[1]))
        self.stack = [START] * N_PLAYERS
        self.total_bet = [0] * N_PLAYERS
        self.street_bet = [0] * N_PLAYERS
        self.folded = [False] * N_PLAYERS
        self.pot = 0
        self.street = 0
        self.board = ()
        self.bet = 0
        self.last_raise = BB
        self.history = []
        self.last_aggressor = None
        self.to_act = None
        self.done = False
        self.showdown = False
        self.winners = ()
        self.profit = None
        self._post(self.order[1], SB)
        self._post(self.order[2], BB)
        self.bet = BB
        self._pending = set(range(N_PLAYERS))
        self._cursor = 3
        self._advance()

    # ---- reading the state -------------------------------------------------------------------

    def to_call(self, p):
        return min(self.bet - self.street_bet[p], self.stack[p])

    def legal(self):
        """Mask over (fold, check/call, pot raise, all-in) for the player to act."""
        p = self.to_act
        stack = self.stack[p]
        owe = self.bet - self.street_bet[p]
        # Facing an all-in, calling already commits every chip: only fold or call.
        open_ = owe < stack and any(q != p and not self.folded[q] and self.stack[q] > 0
                                    for q in range(N_PLAYERS))
        # A pot raise that would take the whole stack is offered as all-in only.
        return (owe > 0, True, open_ and pot_raise_cost(self.pot, owe) < stack, open_)

    def observe(self, p=None):
        """Raw observation for player `p` (default: the player to act). Contains no hidden cards
        except the teammates' hole cards of a sharing team."""
        if p is None:
            p = self.to_act
        owe = self.to_call(p)
        stack = self.stack
        return {
            "player": p,
            "team": TEAM[p],
            "member": MEMBER[p],
            "teammates": MATES[p],
            "hole": self.holes[p],
            "board": self.board,
            "street": self.street,
            "pot": self.pot,
            "bet": self.bet,
            "to_call": owe,
            "raise_cost": pot_raise_cost(self.pot, owe),
            "last_raise": self.last_raise,
            "order": self.order,
            "button": self.order[0],
            "position": self.position[p],
            "stack": tuple(stack),
            "street_bet": tuple(self.street_bet),
            "total_bet": tuple(self.total_bet),
            "folded": tuple(self.folded),
            "all_in": tuple(stack[q] == 0 for q in range(N_PLAYERS)),
            "history": tuple(self.history),
            "last_aggressor": self.last_aggressor,
            "legal": self.legal() if p == self.to_act else None,
            "mate_holes": {q: self.holes[q] for q in MATES[p]} if self.share[TEAM[p]] else None,
        }

    def all_holes(self):
        """Training only (e.g. a centralised critic). Never pass this to an actor."""
        return self.holes

    def result(self):
        """Public outcome once `done`. Hole cards are not included."""
        assert self.done
        return {
            "done": True,
            "profit": tuple(self.profit),
            "showdown": self.showdown,
            "winners": self.winners,
            "board": self.board,
            "folded": tuple(self.folded),
            "history": tuple(self.history),
            "order": self.order,
        }

    # ---- playing -----------------------------------------------------------------------------

    def step(self, action):
        """Apply the action of the player to act. Returns True when the hand is over."""
        if self.done:
            raise RuntimeError("hand is already over")
        p = self.to_act
        if not 0 <= action <= ALLIN or not self.legal()[action]:
            raise ValueError(f"illegal action {action} for player {p}")
        chips = 0
        if action == FOLD:
            self.folded[p] = True
        else:
            owe = self.to_call(p)
            chips = owe if action == CALL else pot_raise_cost(self.pot, owe) if action == RAISE else self.stack[p]
            self._post(p, chips)
            if self.street_bet[p] > self.bet:
                self.last_raise = self.street_bet[p] - self.bet
                self.bet = self.street_bet[p]
                self.last_aggressor = p
                self._pending = {q for q in range(N_PLAYERS) if q != p and not self.folded[q] and self.stack[q] > 0}
        self.history.append((p, self.street, action, chips))
        self._pending.discard(p)
        self._advance()
        return self.done

    def _post(self, p, chips):
        assert 0 <= chips <= self.stack[p]
        self.stack[p] -= chips
        self.total_bet[p] += chips
        self.street_bet[p] += chips
        self.pot += chips

    def _advance(self):
        """Find the next player to act, moving to the next street or ending the hand as needed."""
        while True:
            alive = [p for p in range(N_PLAYERS) if not self.folded[p]]
            if len(alive) == 1:
                return self._finish(alive)
            can = [p for p in alive if self.stack[p] > 0]
            self._pending.intersection_update(can)
            if len(can) <= 1 and all(self.street_bet[p] >= self.bet for p in can):
                self._pending.clear()  # nobody is left to bet against
            if self._pending:
                while self.order[self._cursor % N_PLAYERS] not in self._pending:
                    self._cursor += 1
                self.to_act = self.order[self._cursor % N_PLAYERS]
                self._cursor += 1
                return
            if self.street == 3 or len(can) <= 1:
                # River finished, or everyone left is all-in: the rest of the board comes with no betting.
                self.board = self.deal.board
                return self._finish(alive)
            self.street += 1
            self.board = self.deal.board[:BOARD_CARDS[self.street]]
            self.street_bet = [0] * N_PLAYERS
            self.bet = 0
            self.last_raise = BB
            self._pending = set(can)
            self._cursor = 1

    def _finish(self, alive):
        if len(alive) == 1:
            winners = alive
        else:
            # Stacks are equal, so everyone still in has paid the same: one pot, no side pots.
            assert len({self.total_bet[p] for p in alive}) == 1
            ranks = {p: rank_hand(self.holes[p] + self.board) for p in alive}
            best = max(ranks.values())
            winners = [p for p in alive if ranks[p] == best]
            self.showdown = True
        share = self.pot / len(winners)  # split exactly, fractions of a chip allowed
        self.profit = [float(-b) for b in self.total_bet]
        for p in winners:
            self.profit[p] += share
        self.winners = tuple(winners)
        self.to_act = None
        self.done = True


def play_hand(policies, deal, rngs, share=None):
    """Play one hand between two team policies (index = team). Returns `Hand.result()`.

    A policy controls the three players of its team:
        policy.act(obs, legal, rng) -> action     required
        policy.share                              optional bool, default False
        policy.begin_hand()                       optional, reset any per-hand hidden state here
        policy.end_hand(team, result)             optional
    `rngs` holds one `random.Random` per team; a policy must draw its randomness from it.
    """
    if share is None:
        share = tuple(bool(getattr(pol, "share", False)) for pol in policies)
    hand = Hand(deal, share)
    for pol in policies:
        begin = getattr(pol, "begin_hand", None)
        if begin:
            begin()
    while not hand.done:
        obs = hand.observe()
        team = obs["team"]
        hand.step(policies[team].act(obs, obs["legal"], rngs[team]))
    result = hand.result()
    for team, pol in enumerate(policies):
        end = getattr(pol, "end_hand", None)
        if end:
            end(team, result)
    return result
