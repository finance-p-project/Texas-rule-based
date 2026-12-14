"""Network inputs built from the common engine's raw observation.

Actor input: what the acting player is allowed to see. The teammate block is filled only for
card-sharing types (B, D, E) and is zero otherwise.
Critic input (training only, MAPPO): the actor input plus the hole cards of the other five players.
"""
import json
from pathlib import Path

import numpy as np

from holdem_common import START, RAISE, ALLIN

RANKS = "23456789TJQKA"
N_FEAT = 15
N_ACTIONS = 4
_PREFLOP = json.loads(Path(__file__).with_name("preflop_equity.json").read_text(encoding="utf8"))


# ----- hand features ---------------------------------------------------------------------
def _straight(mask):
    if mask & (1 << 14):
        mask |= 1 << 1
    for top in range(14, 4, -1):
        need = 0b11111 << (top - 4)
        if mask & need == need:
            return top
    return 0


def hand_category(cards):
    """0 high card .. 8 straight flush, for 1-7 cards."""
    counts = [0] * 15
    suit_masks = [0, 0, 0, 0]
    mask = 0
    for c in cards:
        r = c // 4 + 2
        counts[r] += 1
        mask |= 1 << r
        suit_masks[c % 4] |= 1 << r
    for sm in suit_masks:
        if bin(sm).count("1") >= 5 and _straight(sm):
            return 8
    n4 = n3 = n2 = 0
    for k in counts:
        if k == 4:
            n4 += 1
        elif k == 3:
            n3 += 1
        elif k == 2:
            n2 += 1
    if n4:
        return 7
    if n3 and (n2 or n3 > 1):
        return 6
    if any(bin(sm).count("1") >= 5 for sm in suit_masks):
        return 5
    if _straight(mask):
        return 4
    if n3:
        return 3
    if n2 >= 2:
        return 2
    if n2:
        return 1
    return 0


def draws(cards, board_len):
    """(flush draw, open-ended or double gutshot, gutshot) on the flop and turn."""
    if board_len not in (3, 4):
        return 0.0, 0.0, 0.0
    suit_counts = [0, 0, 0, 0]
    mask = 0
    for c in cards:
        suit_counts[c % 4] += 1
        mask |= 1 << (c // 4 + 2)
    flush_draw = float(max(suit_counts) == 4)
    if _straight(mask):
        return flush_draw, 0.0, 0.0
    outs = sum(1 for r in range(2, 15) if not mask & (1 << r) and _straight(mask | (1 << r)))
    return flush_draw, float(outs >= 2), float(outs == 1)


def preflop_key(hole):
    a, b = sorted((c // 4 + 2 for c in hole), reverse=True)
    if a == b:
        return RANKS[a - 2] * 2
    return RANKS[a - 2] + RANKS[b - 2] + ("s" if hole[0] % 4 == hole[1] % 4 else "o")


def hand_features(hole, board, cache=None):
    """[equity vs 1 random hand, vs 5 random hands, category one-hot x9, 3 draws, improves on the board].
    Uses only these two hole cards and the visible board."""
    key = (hole, len(board))
    if cache is not None and key in cache:
        return cache[key]
    f = [0.0] * N_FEAT
    f[0], f[1] = _PREFLOP[preflop_key(hole)][:2]
    if board:
        cards = hole + board
        cat = hand_category(cards)
        f[2 + cat] = 1.0
        f[11], f[12], f[13] = draws(cards, len(board))
        f[14] = float(cat > hand_category(board))
    else:
        f[2 + (1 if hole[0] // 4 == hole[1] // 4 else 0)] = 1.0
    if cache is not None:
        cache[key] = f
    return f


# ----- suit canonicalisation (suits relabelled in order of first appearance) ---------------
def _by_rank(cards):
    return sorted(cards, key=lambda c: (-(c // 4), c % 4))


def suit_map(hole, board):
    m = {}
    for c in _by_rank(hole) + _by_rank(board[:3]) + list(board[3:]):
        m.setdefault(c % 4, len(m))
    return m


def canon(c, m):
    s = c % 4
    if s not in m:
        m[s] = len(m)
    return c - s + m[s]


# ----- layout ------------------------------------------------------------------------------
O_HOLE, O_BOARD, O_STREET, O_FEAT = 0, 52, 104, 108
O_BET = O_FEAT + N_FEAT              # 123: 13 betting scalars
O_POS = O_BET + 13                   # 136: position one-hot 6 + players in hand + players with chips
O_OTHERS = O_POS + 8                 # 144: 5 other seats x 6
O_HIST = O_OTHERS + 30               # 174: 4 streets x 6 seats x 4 actions
O_AGG = O_HIST + 4 * 6 * N_ACTIONS   # 270: last aggressor, 4 streets x (6 seats + none)
O_MATES = O_AGG + 4 * 7              # 298: 2 teammates x (52 + N_FEAT), sharing types only
CARD_BLOCK = 52 + N_FEAT
ACTOR_DIM = O_MATES + 2 * CARD_BLOCK     # 432
CRITIC_DIM = ACTOR_DIM + 5 * CARD_BLOCK  # 767


def _cards(x, base, hole, board, m, cache):
    for c in _by_rank(hole):
        x[base + canon(c, m)] = 1.0
    x[base + 52:base + CARD_BLOCK] = hand_features(hole, board, cache)


def encode_actor(obs, x, cache=None):
    """Fill x[:ACTOR_DIM] (assumed zero) from one observation dict."""
    p, hole, board, street = obs["player"], obs["hole"], obs["board"], obs["street"]
    order, pos = obs["order"], obs["position"]
    stack, street_bet, total_bet, folded = obs["stack"], obs["street_bet"], obs["total_bet"], obs["folded"]
    m = suit_map(hole, board)
    for c in hole:
        x[O_HOLE + canon(c, m)] = 1.0
    for c in board:
        x[O_BOARD + canon(c, m)] = 1.0
    x[O_STREET + street] = 1.0
    x[O_FEAT:O_FEAT + N_FEAT] = hand_features(hole, board, cache)

    pot, owe, cost, mine = obs["pot"], obs["to_call"], obs["raise_cost"], stack[p]
    legal = obs["legal"] or (False,) * N_ACTIONS
    x[O_BET:O_BET + 13] = (
        pot / (3 * START), owe / START, min(cost, START) / START, mine / START,
        total_bet[p] / START, street_bet[p] / START, owe / (pot + owe), min(mine / pot, 10.0) / 10.0,
        obs["bet"] / START, obs["last_raise"] / START, float(owe >= mine), float(legal[RAISE]), float(legal[ALLIN]))

    x[O_POS + pos] = 1.0
    x[O_POS + 6] = (6 - sum(folded)) / 6
    x[O_POS + 7] = sum(1 for q in range(6) if not folded[q] and stack[q] > 0) / 6
    team = obs["team"]
    rel = [0] * 6
    for k in range(6):
        q = order[(pos + k) % 6]
        rel[q] = k
        if k:
            b = O_OTHERS + (k - 1) * 6
            x[b] = float(not folded[q])
            x[b + 1] = float(q // 3 == team)
            x[b + 2] = stack[q] / START
            x[b + 3] = street_bet[q] / START
            x[b + 4] = total_bet[q] / START
            x[b + 5] = float(stack[q] == 0)

    aggressor = [None] * 4
    for q, st, a, _ in obs["history"]:
        x[O_HIST + (st * 6 + rel[q]) * N_ACTIONS + a] += 1 / 3
        if a >= RAISE:  # a pot raise or an all-in always lifts the bet
            aggressor[st] = rel[q]
    for st in range(street + 1):
        x[O_AGG + st * 7 + (6 if aggressor[st] is None else aggressor[st])] = 1.0

    mates = obs["mate_holes"]
    if mates is not None:
        for slot, q in enumerate(sorted(mates, key=lambda q: rel[q])):
            _cards(x, O_MATES + slot * CARD_BLOCK, mates[q], board, m, cache)
    return x


def encode_critic(obs, holes, x, cache=None):
    """Fill x[:CRITIC_DIM] (assumed zero): the actor input followed by the other five hands in seat
    order. `holes` comes from Hand.all_holes() and exists only during training."""
    encode_actor(obs, x, cache)
    order, pos, board = obs["order"], obs["position"], obs["board"]
    m = suit_map(obs["hole"], board)
    for k in range(1, 6):
        q = order[(pos + k) % 6]
        _cards(x, ACTOR_DIM + (k - 1) * CARD_BLOCK, holes[q], board, m, cache)
    return x


def encode_actor_row(obs, cache=None):
    return encode_actor(obs, np.zeros(ACTOR_DIM, dtype=np.float32), cache)
