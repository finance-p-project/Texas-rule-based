"""Research-only team elimination tournament, virtual chips, fixed blinds.

Uses the existing no-limit hand engine without changing its single-hand API.
Tournament boundaries are explicit: start_hand() between hands, reset() after
a terminal match or administrative truncation. No automatic replenishment.
"""
import json
from collections import Counter
from team_behavior_metrics import decision_context, count_decision, count_settlement, stratified_context, count_stratified
from pathlib import Path
from random import Random
from poker_env import PokerEnv, DECK


DEAL_MODES = ('standard', 'duplicate')


def duplicate_deck(seed, hand_number):
    """Fixed physical-seat deal for a one-based hand index, independent of play."""
    if type(hand_number) is not int or hand_number < 1:
        raise ValueError('Hand number must be positive')
    deck = list(DECK)
    Random(f'duplicate-deal-v1:{seed}:{hand_number}').shuffle(deck)
    return deck


class TournamentHand(PokerEnv):
    """One hand with stable seat IDs and zero-stack eliminated seats."""
    def __init__(self, stacks, small_blind=5, big_blind=10, teams=(0,1,0,1,0,1)):
        stacks = tuple(stacks)
        if len(stacks) != 6 or any(type(x) != int or x < 0 for x in stacks):
            raise ValueError('Six nonnegative integer stacks required')
        super().__init__(tuple(max(1, x) for x in stacks), small_blind, big_blind, teams)
        if not all(any(stacks[p] > 0 for p in range(6) if self.teams[p] == t) for t in (0,1)):
            raise ValueError('Both teams need a surviving seat')
        self.initial = stacks
        self.alive_at_start = tuple(x > 0 for x in stacks)

    def reset(self, seed=0, dealer=0, deck=None, deal_mode='standard'):
        if deal_mode not in DEAL_MODES:
            raise ValueError('Unknown deal mode')
        if type(dealer) != int or not 0 <= dealer < 6 or not self.alive_at_start[dealer]:
            raise ValueError('Dealer must be a surviving seat')
        self.dealer = dealer
        self.stacks = list(self.initial)
        self.contributed = [0]*6
        self.street_bets = [0]*6
        self.folded = [not alive for alive in self.alive_at_start]
        self.board = []
        self.history = []
        self.payouts = [0]*6
        self.pots = []
        self.revealed = {}
        self.done = False
        self.street = 0
        self.actor = None
        self._deck = list(DECK if deck is None else deck)
        if len(self._deck) != 52 or set(self._deck) != set(DECK):
            raise ValueError('Invalid deck')
        if deck is None:
            Random(seed).shuffle(self._deck)
        order = [p for p in self._order((dealer+1)%6) if self.alive_at_start[p]]
        self._hole = [[] for _ in range(6)]
        # Duplicate: reserve two cards for every physical seat, including
        # eliminated seats. Discard their cards without exposing them.
        # The remaining deck always begins at offset 12, including burns.
        if deal_mode == 'duplicate':
            for _ in range(2):
                for p in range(6):
                    card = self._draw()
                    if self.alive_at_start[p]:
                        self._hole[p].append(card)
        else:
            for _ in range(2):
                for p in order:
                    self._hole[p].append(self._draw())
        # Heads-up: button is small blind, acts first preflop and last postflop.
        self.sb_seat, self.bb_seat = (dealer, order[0]) if len(order) == 2 else tuple(order[:2])
        for p, amount in ((self.sb_seat, self.sb), (self.bb_seat, self.bb)):
            paid = min(amount, self.stacks[p])
            self._pay(p, paid)
            self.history.append((self.street, p, 'blind', paid))
        self.current_bet = self.bb
        self.min_raise = self.bb
        self._acted = {}
        self._pending = set(self._active())
        self._advance((self.bb_seat+1)%6)
        return self.observation()

    def public_observation(self):
        obs = super().public_observation()
        obs.update(alive_at_hand_start=self.alive_at_start,
                   small_blind=self.sb, big_blind=self.bb,
                   small_blind_seat=self.sb_seat, big_blind_seat=self.bb_seat)
        return obs


class TeamTournament:
    """A match is a sequence of hands until one team has no chips.

    reset() returns nothing; start_hand() starts exactly one hand.
    step() returns the next action observation, or None at a hand boundary.
    A None observation is NOT necessarily a terminal tournament.
    Read terminated/truncated and last_result separately.
    """
    def __init__(self, starting_stack=1000, small_blind=5, big_blind=10,
                 teams=(0,1,0,1,0,1), max_hands=2000, seed=0, dealer=0,
                 deal_mode='standard', team_metrics=False):
        self.team_metrics = team_metrics
        if deal_mode not in DEAL_MODES:
            raise ValueError('Unknown deal mode')
        self.deal_mode = deal_mode
        # Reuse original engine validation for stacks, blinds and team labels.
        config = PokerEnv(starting_stack, small_blind, big_blind, teams)
        if type(max_hands) != int or max_hands < 1:
            raise ValueError('max_hands must be positive')
        self.initial = config.initial
        self.sb, self.bb, self.teams = config.sb, config.bb, config.teams
        self.max_hands = max_hands
        self.terminated = self.truncated = False
        self._started = False
        self.reset(seed=seed, dealer=dealer)

    @property
    def done(self):
        return self.terminated or self.truncated

    def reset(self, seed=0, dealer=0):
        if self._started and not self.done:
            raise RuntimeError('Cannot replenish chips during an ongoing match')
        if type(dealer) != int or not 0 <= dealer < 6:
            raise ValueError('Invalid dealer')
        self.rng = Random(seed)
        self.seed = seed
        self.stacks = list(self.initial)
        self.next_dealer = dealer
        self.hand = None
        self.hand_number = 0
        self.terminated = self.truncated = False
        self.winner = None
        self.last_result = None
        self.hand_log = []
        self.action_log = []
        self.behavior_counts = [Counter(), Counter()]
        self.stratified_counts = [{}, {}]
        self.eliminations = []
        self._started = True

    def start_hand(self, deck=None):
        if self.done:
            raise RuntimeError('Match is over; reset before starting another')
        if self.hand is not None and not self.hand.done:
            raise RuntimeError('Current hand has not finished')
        dealer = next((self.next_dealer+i)%6 for i in range(6)
                      if self.stacks[(self.next_dealer+i)%6] > 0)
        hand = TournamentHand(self.stacks, self.sb, self.bb, self.teams)
        # Keep standard RNG behavior unchanged. Explicit decks retain their
        # mode-specific interpretation (physical seats in duplicate mode).
        hand_seed = self.rng.getrandbits(64)
        if self.deal_mode == 'duplicate' and deck is None:
            deck = duplicate_deck(self.seed, self.hand_number + 1)
        hand.reset(seed=hand_seed, dealer=dealer, deck=deck,
                   deal_mode=self.deal_mode)
        self.hand_number += 1
        self.hand = hand
        if self.hand.done:
            self._settle()
        return self.observation()

    def observation(self):
        if self.hand is None or self.hand.done or self.done:
            return None
        obs = self.hand.observation()
        obs.update(hand_number=self.hand_number,
                   stack_bb=tuple(x/self.bb for x in self.hand.stacks),
                   surviving_counts=tuple(sum(a and t==team for a,t in
                                              zip(self.hand.alive_at_start,self.teams))
                                          for team in (0,1)))
        return obs

    def step(self, action, amount=None):
        if self.hand is None or self.hand.done or self.done:
            raise RuntimeError('Start a new hand before taking an action')
        hand = self.hand
        p = hand.actor
        stack = hand.stacks[p]
        street = hand.street
        pot = sum(hand.contributed)
        previous = hand.street_bets[p]
        legal = hand.legal_actions()
        context = decision_context(hand) if self.team_metrics else None
        snapshot = stratified_context(hand, context) if context is not None else None
        # Validate with the engine before recording anything.
        hand.step(action, amount)
        if context is not None:
            count_decision(self.behavior_counts[self.teams[p]], context, action)
        paid = amount-previous if action=='raise' else (legal[action] if action=='call' else 0)
        if snapshot is not None:
            count_stratified(self.stratified_counts[self.teams[p]], snapshot, action, paid>0 and paid==stack)
        self.action_log.append(dict(hand=self.hand_number, seat=p, team=self.teams[p],
            street=('preflop','flop','turn','river')[street], action=action,
            raise_to=amount, paid=paid, stack_before=stack, stack_bb=stack/self.bb,
            pot_before=pot, big_blind=self.bb, all_in=paid>0 and paid==stack))
        if hand.done:
            self._settle()
        return self.observation()

    def _settle(self):
        hand = self.hand
        result = hand.result()
        self.stacks = list(result['final_stacks'])
        if sum(self.stacks) != sum(self.initial) or min(self.stacks) < 0:
            raise RuntimeError('Chip conservation violation')
        if self.team_metrics:
            count_settlement(self.behavior_counts, hand)
        eliminated = [p for p in range(6) if hand.initial[p] > 0 and self.stacks[p] == 0]
        self.eliminations.extend(dict(hand=self.hand_number, seat=p, team=self.teams[p])
                                 for p in eliminated)
        alive = tuple(sum(s>0 and t==team for s,t in zip(self.stacks,self.teams))
                      for team in (0,1))
        if 0 in alive:
            self.terminated = True
            self.winner = 0 if alive[0] else 1
        elif self.hand_number >= self.max_hands:
            self.truncated = True  # No winner assigned at the administrative limit.
        # Moving button: next surviving seat clockwise. No dead-button scheme.
        self.next_dealer = (hand.dealer+1)%6
        self.last_result = dict(hand=self.hand_number, dealer=hand.dealer,
            small_blind_seat=hand.sb_seat, big_blind_seat=hand.bb_seat,
            small_blind=self.sb, big_blind=self.bb,
            starting_stacks=hand.initial, final_stacks=tuple(self.stacks),
            individual_rewards=result['individual_rewards'], team_rewards=result['team_rewards'],
            surviving_counts=alive, eliminated=tuple(eliminated),
            terminated=self.terminated, truncated=self.truncated, winner=self.winner)
        self.hand_log.append(self.last_result.copy())

    def save_log(self, path):
        """Export public action/hand logs; refuse to overwrite an existing file."""
        data = dict(format='team-tournament-v1', seed=self.seed,
            deal_mode=self.deal_mode,
            initial_stacks=self.initial, teams=self.teams, small_blind=self.sb,
            big_blind=self.bb, max_hands=self.max_hands, hand_number=self.hand_number,
            final_stacks=tuple(self.stacks), terminated=self.terminated,
            truncated=self.truncated, winner=self.winner,
            hands=self.hand_log, actions=self.action_log, eliminations=self.eliminations)
        if self.hand is not None and not self.hand.done:
            raise RuntimeError('Save logs at a hand boundary')
        with Path(path).open('x', encoding='utf8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)

