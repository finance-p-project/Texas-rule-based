"""Observation (actor / IPPO critic) and agent-specific global state (MAPPO critic).

Everything an actor sees is information the acting player would have at a real table:
own cards, board, betting so far, who is a teammate. The global state adds the other
five players' hole cards and is only ever fed to the MAPPO critic.
"""
import json
from pathlib import Path

import numpy as np

from holdem_marl import START, BB
from .engine import K_FOLD, K_CHECK, K_CALL, K_BET, K_RAISE

RANKS = "23456789TJQKA"
CATEGORIES = 9  # high card .. straight flush, as holdem_marl.rank_hand()[0]
N_FEAT = 15
_TABLE_PATH = Path(__file__).with_name("preflop_equity.json")


# ----- fast hand category ----------------------------------------------------
def _straight(mask):
    """mask: bit r set for rank r (2..14); ace also counts as 1."""
    if mask & (1 << 14):
        mask |= 1 << 1
    for top in range(14, 4, -1):
        need = 0b11111 << (top - 4)
        if mask & need == need:
            return top
    return 0


def hand_category(cards):
    """rank_hand(cards)[0] for 1-7 cards, without the full tie-break tuple."""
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
    """(flush draw, open-ended/double-gutshot, gutshot) on flop/turn; zeros otherwise."""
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


# ----- preflop equity table --------------------------------------------------
def preflop_key(hole):
    a, b = sorted((c // 4 + 2 for c in hole), reverse=True)
    if a == b:
        return RANKS[a - 2] * 2
    return RANKS[a - 2] + RANKS[b - 2] + ("s" if hole[0] % 4 == hole[1] % 4 else "o")


def _equity_worker(args):
    from holdem_marl import rank_hand
    import random
    key, trials, seed = args
    hi, lo = RANKS.index(key[0]) + 2, RANKS.index(key[1]) + 2
    suited = len(key) == 3 and key[2] == "s"
    hole = [(hi - 2) * 4, (lo - 2) * 4 + (0 if suited else 1)]
    rest = [c for c in range(52) if c not in hole]
    rng = random.Random(seed)
    hu = six = 0.0
    for _ in range(trials):
        cards = rng.sample(rest, 15)
        board = cards[10:]
        me = rank_hand(hole + board)
        opp = [rank_hand(cards[2 * k:2 * k + 2] + board) for k in range(5)]
        hu += 1.0 if me > opp[0] else 0.5 if me == opp[0] else 0.0
        best = max(opp)
        if me > best:
            six += 1.0
        elif me == best:
            six += 1.0 / (1 + sum(o == me for o in opp))
    return key, hu / trials, six / trials


def build_preflop_table(trials=4000, workers=None):
    """Monte Carlo equity of each of the 169 starting hands vs 1 and vs 5 random hands."""
    from multiprocessing import Pool
    keys = []
    for i in range(12, -1, -1):
        for j in range(i, -1, -1):
            if i == j:
                keys.append(RANKS[i] * 2)
            else:
                keys += [RANKS[i] + RANKS[j] + "s", RANKS[i] + RANKS[j] + "o"]
    with Pool(workers) as pool:
        rows = pool.map(_equity_worker, [(k, trials, 1000 + n) for n, k in enumerate(keys)])
    table = {k: [round(hu, 4), round(six, 4)] for k, hu, six in rows}
    # Percentile of each hand by 6-max equity, weighted by number of combos (used by the tight bot).
    combos = {k: 6 if len(k) == 2 else 4 if k[2] == "s" else 12 for k in table}
    order = sorted(table, key=lambda k: table[k][1])
    seen = 0
    for k in order:
        seen += combos[k]
        table[k].append(round(seen / 1326, 4))
    _TABLE_PATH.write_text(json.dumps(table, indent=0), encoding="utf8")
    return table


_PREFLOP = None


def preflop(hole):
    """[equity vs 1 random hand, equity vs 5 random hands, percentile]."""
    global _PREFLOP
    if _PREFLOP is None:
        _PREFLOP = json.loads(_TABLE_PATH.read_text(encoding="utf8"))
    return _PREFLOP[preflop_key(hole)]


# ----- per-player hand features (cached per hand/street) ---------------------
def hand_features(table, pid):
    key = (table.street, pid)
    f = table.cache.get(key)
    if f is not None:
        return f
    hole, board = table.holes[pid], table.board
    f = np.zeros(N_FEAT, dtype=np.float32)
    hu, six, _ = preflop(hole)
    f[0], f[1] = hu, six
    if board:
        cat = hand_category(hole + board)
        f[2 + cat] = 1.0
        f[11:14] = draws(hole + board, len(board))
        f[14] = float(cat > hand_category(board))
    else:
        f[2 + (1 if hole[0] // 4 == hole[1] // 4 else 0)] = 1.0
    table.cache[key] = f
    return f


# ----- suit canonicalisation -------------------------------------------------
def _by_rank(cards):
    return sorted(cards, key=lambda c: (-(c // 4), c % 4))


def suit_map(hole, board):
    """Relabel suits in order of first appearance (hole, then flop, turn, river)."""
    m = {}
    for c in _by_rank(hole) + _by_rank(board[:3]) + list(board[3:]):
        m.setdefault(c % 4, len(m))
    return m


def canon(c, m):
    s = c % 4
    if s not in m:
        m[s] = len(m)
    return c - s + m[s]


# ----- observation -----------------------------------------------------------
# Layout (see OBS_DIM): hole 52 | board 52 | street 4 | hand features 15 | betting 6 |
# position 6 + players-to-act 1 | 5 other seats x 5 | history 4 streets x 6 seats x 5 kinds |
# last aggressor 4 streets x 7.
O_HOLE, O_BOARD, O_STREET, O_FEAT = 0, 52, 104, 108
O_BET = O_FEAT + N_FEAT          # 123
O_POS = O_BET + 6                # 129
O_OTHERS = O_POS + 7             # 136
O_HIST = O_OTHERS + 25           # 161
O_AGG = O_HIST + 4 * 6 * 5       # 281
OBS_DIM = O_AGG + 4 * 7          # 309
GLOBAL_DIM = OBS_DIM + 5 * (52 + N_FEAT)  # 644
TEAM_DIM = OBS_DIM + 2 * (52 + N_FEAT)    # 443


def encode_obs(table, pid, out=None):
    x = np.zeros(OBS_DIM, dtype=np.float32) if out is None else out
    m = suit_map(table.holes[pid], table.board)
    for c in table.holes[pid]:
        x[O_HOLE + canon(c, m)] = 1.0
    for c in table.board:
        x[O_BOARD + canon(c, m)] = 1.0
    s = table.street
    x[O_STREET + s] = 1.0
    x[O_FEAT:O_FEAT + N_FEAT] = hand_features(table, pid)
    pot = sum(table.paid)
    owe = table.bet - table.street_paid[pid]
    x[O_BET:O_BET + 6] = (pot / START, owe / START, table.paid[pid] / START,
                          table.street_paid[pid] / START, table.raises / 3, owe / (pot + owe))
    pos = table.position[pid]
    x[O_POS + pos] = 1.0
    x[O_POS + 6] = (len(table.pending) - (pid in table.pending)) / 5
    mine = pid < 3
    for k in range(1, 6):
        other = table.seats[(pos + k) % 6]
        b = O_OTHERS + (k - 1) * 5
        x[b] = other in table.active
        x[b + 1] = (other < 3) == mine
        x[b + 2] = table.street_paid[other] / START
        x[b + 3] = table.paid[other] / START
        x[b + 4] = other in table.pending
    for st in range(s + 1):
        kinds = table.kinds[st]
        agg = table.aggressor[st]
        for k in range(6):
            other = table.seats[(pos + k) % 6]
            row = kinds[other]
            b = O_HIST + (st * 6 + k) * 5
            for j in range(5):
                if row[j]:
                    x[b + j] = row[j] / 3
            if agg == other:
                x[O_AGG + st * 7 + k] = 1.0
        if agg is None:
            x[O_AGG + st * 7 + 6] = 1.0
    return x


def encode_global(table, pid, out=None):
    """Agent-specific global state: o_i plus the other five hands (seat order relative to i)."""
    x = np.zeros(GLOBAL_DIM, dtype=np.float32) if out is None else out
    encode_obs(table, pid, x[:OBS_DIM])
    m = suit_map(table.holes[pid], table.board)
    pos = table.position[pid]
    for k in range(1, 6):
        other = table.seats[(pos + k) % 6]
        b = OBS_DIM + (k - 1) * (52 + N_FEAT)
        for c in _by_rank(table.holes[other]):
            x[b + canon(c, m)] = 1.0
        x[b + 52:b + 52 + N_FEAT] = hand_features(table, other)
    return x


def encode_team(table, pid, out=None):
    """Team-level critic state: o_i plus the hands of the two teammates only (seat order relative to i).
    Opponents' hands are never included."""
    x = np.zeros(TEAM_DIM, dtype=np.float32) if out is None else out
    encode_obs(table, pid, x[:OBS_DIM])
    m = suit_map(table.holes[pid], table.board)
    pos = table.position[pid]
    mine = pid < 3
    slot = 0
    for k in range(1, 6):
        other = table.seats[(pos + k) % 6]
        if (other < 3) != mine:
            continue
        b = OBS_DIM + slot * (52 + N_FEAT)
        for c in _by_rank(table.holes[other]):
            x[b + canon(c, m)] = 1.0
        x[b + 52:b + 52 + N_FEAT] = hand_features(table, other)
        slot += 1
    return x


# critic mode -> (critic input size, encoder or None for the plain observation, run-folder prefix)
CRITICS = {
    "local": (OBS_DIM, None, "ippo"),             # IPPO
    "team": (TEAM_DIM, encode_team, "mappo_team"),  # MAPPO, team-level critic (teammates' hands)
    "global": (GLOBAL_DIM, encode_global, "mappo"),  # MAPPO, full-information critic (all hands)
}


def mask_array(table):
    return np.array(table.mask(), dtype=bool)
