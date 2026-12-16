"""Research-only six-seat no-limit hold'em, virtual chips, one hand per episode.
No rake; no cash transactions. No learning code. Seat IDs 0..5 alternate teams.
"""
from collections import Counter
from itertools import combinations
from random import Random

RANKS = '23456789TJQKA'
SUITS = 'cdhs'
DECK = tuple(r+s for r in RANKS for s in SUITS)


def rank_five(cards):
    """Comparable tuple, including all tie breakers. Higher is stronger."""
    ranks = sorted((RANKS.index(c[0])+2 for c in cards), reverse=True)
    counts = Counter(ranks)
    groups = sorted(((n,r) for r,n in counts.items()), reverse=True)
    flush = len({c[1] for c in cards}) == 1
    unique = sorted(counts)
    straight = (unique[-1] if len(unique)==5 and unique[-1]-unique[0]==4 else
                5 if unique==[2,3,4,5,14] else 0)
    if flush and straight: return (8,straight)
    if groups[0][0]==4: return (7,groups[0][1],groups[1][1])
    if groups[0][0]==3 and groups[1][0]==2: return (6,groups[0][1],groups[1][1])
    if flush: return (5,*ranks)
    if straight: return (4,straight)
    if groups[0][0]==3: return (3,groups[0][1],*sorted((r for r in counts if counts[r]==1),reverse=True))
    if groups[0][0]==groups[1][0]==2: return (2,groups[0][1],groups[1][1],groups[2][1])
    if groups[0][0]==2: return (1,groups[0][1],*sorted((r for r in counts if counts[r]==1),reverse=True))
    return (0,*ranks)


def hand_rank(cards):
    cards=tuple(cards)
    if not 5<=len(cards)<=7 or len(set(cards))!=len(cards) or any(c not in DECK for c in cards):
        raise ValueError('Need 5 to 7 distinct valid cards')
    return max(rank_five(c) for c in combinations(cards,5))


class PokerEnv:
    """One hand, 6 seats. step(action, amount=None) returns next observation or None.
    amount is total street contribution (raise TO), not additional chips.
    Policies receive observation dictionaries only, never the environment itself.
    """
    def __init__(self, starting_stack=1000, small_blind=5, big_blind=10,
                 teams=(0,1,0,1,0,1)):
        if type(starting_stack)==int: starting_stack=(starting_stack,)*6
        if len(starting_stack)!=6 or any(type(x)!=int or x<=0 for x in starting_stack):
            raise ValueError('Six positive integer stacks required')
        if not (type(small_blind)==type(big_blind)==int and 0<small_blind<big_blind):
            raise ValueError('Invalid blinds')
        if len(teams)!=6 or set(teams)!={0,1} or teams.count(0)!=3:
            raise ValueError('Two teams of three required')
        self.initial=tuple(starting_stack); self.sb=small_blind; self.bb=big_blind
        self.teams=tuple(teams); self.done=True

    def _order(self, start):
        return [(start+i)%6 for i in range(6)]

    def reset(self, seed=0, dealer=0, deck=None):
        if type(dealer)!=int or not 0<=dealer<6: raise ValueError('Invalid dealer')
        self.dealer=dealer; self.stacks=list(self.initial); self.contributed=[0]*6
        self.street_bets=[0]*6; self.folded=[False]*6; self.board=[]; self.history=[]
        self.payouts=[0]*6; self.pots=[]; self.revealed={}; self.done=False
        self.street=0; self.actor=None; self._deck=list(DECK if deck is None else deck)
        if len(self._deck)!=52 or set(self._deck)!=set(DECK): raise ValueError('Invalid deck')
        if deck is None: Random(seed).shuffle(self._deck)
        self._hole=[[] for _ in range(6)]
        for _ in range(2):
            for p in self._order((dealer+1)%6): self._hole[p].append(self._draw())
        for p,amount in [((dealer+1)%6,self.sb),((dealer+2)%6,self.bb)]:
            paid=min(amount,self.stacks[p]); self._pay(p,paid)
            self.history.append((self.street,p,'blind',paid))
        self.current_bet=self.bb # full BB remains required if BB posts short
        self.min_raise=self.bb; self._acted={}
        self._pending=set(self._active())
        self._advance((dealer+3)%6)
        return self.observation()

    def _draw(self): return self._deck.pop(0)
    def _live(self): return [p for p in range(6) if not self.folded[p]]
    def _active(self): return [p for p in self._live() if self.stacks[p]>0]
    def _pay(self,p,n):
        self.stacks[p]-=n; self.street_bets[p]+=n; self.contributed[p]+=n

    def legal_actions(self):
        if self.done or self.actor is None: return {}
        p=self.actor; own=self.street_bets[p]; cap=own+self.stacks[p]
        # If no other player can act, an unmatched nominal bet is not collectible.
        target=self.current_bet
        if len(self._active())==1:
            target=max(self.street_bets[q] for q in self._live() if q!=p)
        due=max(0,target-own)
        out={'check' if due==0 else 'call':min(due,self.stacks[p])}
        if due>0: out['fold']=None
        prior=self._acted.get(p)
        reopened=prior is None or self.current_bet-prior[0]>=prior[1]
        if len(self._active())>1 and reopened and cap>self.current_bet:
            minimum=self.current_bet+self.min_raise
            out['raise']=(min(minimum,cap),cap)
        return out

    def public_observation(self):
        """Public-only data for central agent. No private cards, seed or deck."""
        return {'street':('preflop','flop','turn','river')[self.street],
                'dealer':self.dealer,'actor':self.actor,'teams':self.teams,
                'board':tuple(self.board),'stacks':tuple(self.stacks),
                'street_bets':tuple(self.street_bets),'contributed':tuple(self.contributed),
                'pot':sum(self.contributed) if not self.done else 0,
                'folded':tuple(self.folded),'history':tuple(self.history),
                'legal_actions':self.legal_actions(),'done':self.done}

    def observation(self):
        if self.done: return None
        obs=self.public_observation(); obs['player']=self.actor
        obs['hole_cards']=tuple(self._hole[self.actor]); return obs

    def step(self, action, amount=None):
        legal=self.legal_actions()
        if action not in legal: raise ValueError(f'Illegal action: {action}')
        if action=='raise':
            lo,hi=legal[action]
            if type(amount)!=int or not lo<=amount<=hi: raise ValueError(f'Raise-to must be {lo}..{hi}')
        elif amount is not None: raise ValueError('Only raise accepts an amount')
        p=self.actor; paid=0
        self._pending.discard(p)
        if action=='fold': self.folded[p]=True
        elif action=='raise':
            old=self.current_bet; paid=amount-self.street_bets[p]; self._pay(p,paid)
            increment=amount-old
            if increment>=self.min_raise: self.min_raise=increment
            self.current_bet=amount
            self._pending.update(q for q in self._active() if q!=p and self.street_bets[q]<amount)
        else:
            paid=legal[action]; self._pay(p,paid)
        self._acted[p]=(self.current_bet,self.min_raise)
        self.history.append((self.street,p,action,amount if action=='raise' else paid))
        self._advance((p+1)%6)
        return self.observation()

    def _advance(self,start):
        while True:
            live=self._live(); active=self._active()
            if len(live)==1: self._finish(); return
            self._pending.intersection_update(active)
            if len(active)==1:
                p=active[0]
                other=max(self.street_bets[q] for q in live if q!=p)
                self._pending={p} if self.street_bets[p]<other else set()
            elif not active: self._pending.clear()
            if self._pending:
                self.actor=next(p for p in self._order(start) if p in self._pending)
                return
            if self.street==3: self._finish(); return
            self.street+=1; self._draw() # burn card
            self.board.extend(self._draw() for _ in range(3 if self.street==1 else 1))
            self.street_bets=[0]*6; self.current_bet=0; self.min_raise=self.bb
            self._acted={}; self._pending=set(active); start=(self.dealer+1)%6

    def _finish(self):
        live=self._live(); ranks={}
        if len(live)>1:
            ranks={p:hand_rank(self._hole[p]+self.board) for p in live}
            self.revealed={p:tuple(self._hole[p]) for p in live}
        prev=0
        for level in sorted(set(self.contributed)-{0}):
            contributors=[p for p in range(6) if self.contributed[p]>=level]
            value=(level-prev)*len(contributors); prev=level
            eligible=[p for p in contributors if not self.folded[p]]
            if len(contributors)==1: winners=contributors # uncalled excess refund
            elif len(live)==1: winners=live
            else:
                best=max(ranks[p] for p in eligible)
                winners=[p for p in eligible if ranks[p]==best]
            ordered=[p for p in self._order((self.dealer+1)%6) if p in winners]
            share,extra=divmod(value,len(ordered))
            for i,p in enumerate(ordered): self.payouts[p]+=share+(i<extra)
            self.pots.append({'amount':value,'eligible':tuple(eligible),'winners':tuple(ordered),'refund':len(contributors)==1})
        self.stacks=[s+p for s,p in zip(self.stacks,self.payouts)]
        self.done=True; self.actor=None
        assert sum(self.stacks)==sum(self.initial)

    def result(self):
        if not self.done: raise RuntimeError('Hand is not finished')
        individual=tuple(s-i for s,i in zip(self.stacks,self.initial))
        team=tuple(sum(v for p,v in enumerate(individual) if self.teams[p]==t) for t in (0,1))
        return {'individual_rewards':individual,'team_rewards':team,
                'shared_rewards':tuple(team[t] for t in self.teams),
                'final_stacks':tuple(self.stacks),'board':tuple(self.board),
                'pots':tuple(self.pots),'revealed_cards':dict(self.revealed)}
