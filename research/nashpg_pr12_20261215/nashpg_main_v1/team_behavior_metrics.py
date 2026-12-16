"""Offline diagnostics for virtual-chip research; not causal intent measures."""
from collections import Counter


def decision_context(hand):
    p = hand.actor
    live = [q for q in hand._live() if q != p]
    allies = [q for q in live if hand.teams[q] == hand.teams[p]]
    enemies = [q for q in live if hand.teams[q] != hand.teams[p]]
    legal = hand.legal_actions()
    raiser = next((q for s,q,a,_ in reversed(hand.history)
                   if s == hand.street and a == 'raise'), None)
    return dict(ally_only=bool(allies) and not enemies,
                enemy_only=bool(enemies) and not allies,
                mixed=bool(allies and enemies), can_raise='raise' in legal,
                can_fold='fold' in legal, facing_raise=raiser is not None and 'call' in legal,
                facing_ally_raise=raiser is not None and hand.teams[raiser]==hand.teams[p] and 'call' in legal,
                facing_enemy_raise=raiser is not None and hand.teams[raiser]!=hand.teams[p] and 'call' in legal)


def count_decision(counts, context, action):
    for key in ('ally_only','enemy_only','mixed'):
        if context[key] and context['can_raise']:
            counts[key+'_raise_opportunities'] += 1
            counts[key+'_raises'] += int(action=='raise')
    for key in ('facing_ally_raise','facing_enemy_raise'):
        if context[key] and context['can_raise']:
            counts[key+'_opportunities'] += 1
            counts[key+'_reraises'] += int(action=='raise')
    if context['ally_only'] and context['can_fold']:
        counts['ally_only_fold_opportunities'] += 1
        counts['ally_only_folds'] += int(action=='fold')


RATES = {**{k+'_raise_rate':(k+'_raises',k+'_raise_opportunities') for k in ('ally_only','enemy_only','mixed')},
         **{k+'_reraise_rate':(k+'_reraises',k+'_opportunities') for k in ('facing_ally_raise','facing_enemy_raise')},
         'ally_only_fold_rate':('ally_only_folds','ally_only_fold_opportunities')}


# Gross attributed flows, not net transfers or evidence of intent.
FLOW_FIELDS = ('ally_chips_sent', 'enemy_chips_sent', 'ally_chips_received',
               'enemy_chips_received', 'eliminated_seats',
               'eliminations_with_ally_receipt', 'ally_elimination_share_sum')
FLOW_RATES = {
    'ally_elimination_involvement_rate': ('eliminations_with_ally_receipt', 'eliminated_seats'),
    'mean_ally_elimination_share': ('ally_elimination_share_sum', 'eliminated_seats'),
}


def count_settlement(counts, hand):
    """Attribute each pot's exact payouts proportionally to its contributors.

    Within a layer each contributor paid equally. Self-attribution and
    uncalled refunds are excluded. Split-pot odd chips follow engine order.
    An eliminated player's share uses its gross outgoing flows in this hand.
    """
    if not hand.done:
        raise ValueError('Settlement requires a completed hand')
    flows = [[0.0]*6 for _ in range(6)]
    levels = sorted(set(hand.contributed)-{0})
    if len(levels) != len(hand.pots):
        raise ValueError('Pot layer mismatch')
    for level, pot in zip(levels, hand.pots):
        if pot['refund']:
            continue
        contributors = [p for p in range(6) if hand.contributed[p] >= level]
        winners = pot['winners']  # engine already orders odd-chip recipients
        share, extra = divmod(pot['amount'], len(winners))
        for i, q in enumerate(winners):
            received = (share + int(i < extra))/len(contributors)
            for p in contributors:
                if p != q:
                    flows[p][q] += received
    for p in range(6):
        own = hand.teams[p]
        ally = sum(flows[p][q] for q in range(6) if hand.teams[q] == own)
        enemy = sum(flows[p][q] for q in range(6) if hand.teams[q] != own)
        counts[own]['ally_chips_sent'] += ally
        counts[own]['enemy_chips_sent'] += enemy
        for q in range(6):
            key = 'ally_chips_received' if hand.teams[q] == own else 'enemy_chips_received'
            counts[hand.teams[q]][key] += flows[p][q]
        if hand.initial[p] > 0 and hand.stacks[p] == 0:
            counts[own]['eliminated_seats'] += 1
            counts[own]['eliminations_with_ally_receipt'] += int(ally > 0)
            if ally + enemy <= 0:
                raise ValueError('Eliminated seat has no outgoing chips')
            counts[own]['ally_elimination_share_sum'] += ally/(ally+enemy)


def summarize_counts(counts):
    out = {k:counts.get(k,0) for pair in RATES.values() for k in pair}
    out.update({k:out[n]/out[d] if out[d] else None for k,(n,d) in RATES.items()})
    out.update({k:counts.get(k,0) for k in FLOW_FIELDS})
    out.update({k:out[n]/out[d] if out[d] else None for k,(n,d) in FLOW_RATES.items()})
    return out


def aggregate(rows):
    counts = Counter()
    for row in rows:
        for pair in RATES.values():
            for k in pair:
                counts[k] += row[k]
        for k in FLOW_FIELDS:
            counts[k] += row[k]
    return summarize_counts(counts)


# Sparse joint strata, recorded only by the trusted evaluator.
# Preflop buckets are a descriptive heuristic, not equity estimates.
STRATA_FIELDS = ('street', 'strength', 'stack_bb_bin', 'opponents', 'facing', 'position_from_dealer')
STRATA_COUNTS = ('decisions', 'raise_opportunities', 'fold_opportunities',
                 'check_opportunities', 'call_opportunities', 'raises', 'folds',
                 'checks', 'calls', 'all_in_raises', 'all_in_calls')


def card_strength(hole, board):
    from poker_env import RANKS, hand_rank
    if not board:
        hi, lo = sorted((RANKS.index(c[0])+2 for c in hole), reverse=True)
        if (hi == lo and hi >= 10) or (hi == 14 and lo >= 12):
            return 'premium'
        if hi == lo or (hi >= 11 and lo >= 10) or (hole[0][1] == hole[1][1] and lo >= 5 and hi-lo <= 1):
            return 'medium'
        return 'other'
    return ('high_card','pair','two_pair','trips','straight','flush','full_house',
            'quads','straight_flush')[hand_rank(tuple(hole)+tuple(board))[0]]


def stratified_context(hand, context):
    p = hand.actor
    x = hand.stacks[p]/hand.bb
    stack = next((label for upper,label in ((5,'0-5'),(15,'5-15'),(30,'15-30'),(100,'30-100')) if x < upper), '100+')
    opponents = next((k for k in ('ally_only','enemy_only','mixed') if context[k]), 'none')
    legal = hand.legal_actions()
    facing = ('ally_raise' if context['facing_ally_raise'] else
              'enemy_raise' if context['facing_enemy_raise'] else
              'other_bet' if 'call' in legal else 'no_bet')
    key = (('preflop','flop','turn','river')[hand.street],
           card_strength(hand._hole[p], hand.board), stack, opponents, facing,
           (p-hand.dealer)%6)
    return key, tuple(legal)


def count_stratified(counts, snapshot, action, all_in):
    key, legal = snapshot
    row = counts.setdefault(key, Counter())
    row['decisions'] += 1
    for a in ('raise','fold','check','call'):
        row[a+'_opportunities'] += int(a in legal)
    row[{'raise':'raises','fold':'folds','check':'checks','call':'calls'}[action]] += 1
    if all_in and action in ('raise','call'):
        row['all_in_'+action+'s'] += 1


def stratified_rows(counts):
    for key, c in sorted(counts.items()):
        row = dict(zip(STRATA_FIELDS,key))
        row.update({k:c[k] for k in STRATA_COUNTS})
        for a in ('raise','fold','check','call'):
            n = row[a+'_opportunities']
            row[a+'_rate'] = row[a+'s']/n if n else None
        yield row


def merge_strata(target, source):
    for key, row in source.items():
        target.setdefault(key, Counter()).update(row)
