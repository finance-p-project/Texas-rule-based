"""Per-hand normalized rewards, independent of the learning algorithm.

A/B: each seat's chip delta / its initial stack.
C/D/E/F: total team chip delta / the team's initial stack.
Optional objective-aligned penalty: personal bankruptcy for A/B,
terminal team defeat for C/D/E/F. No additional victory bonus.
"""
from math import isfinite
from tournament_observation import MODES


def reward_mix_for_mode(mode, reward_mix=None):
    """None preserves the original mode-specific objective; lambda is team weight."""
    if mode not in MODES:
        raise ValueError('Unknown mode')
    if reward_mix is None:
        return 0.0 if mode in ('A', 'B') else 1.0
    if not isfinite(reward_mix) or not 0 <= reward_mix <= 1:
        raise ValueError('Reward mix must be finite and in [0,1]')
    return float(reward_mix)


def hand_rewards(result, mode, initial, teams, objective_penalty=0.0, reward_mix=None):
    mix = reward_mix_for_mode(mode, reward_mix)
    if not isfinite(objective_penalty) or objective_penalty < 0:
        raise ValueError('Objective penalty must be finite and nonnegative')
    delta = result['individual_rewards']
    if mix < 1:
        eliminated = set(result['eliminated']) if objective_penalty else set()
        individual = tuple(d/s - objective_penalty*(p in eliminated)
                           for p,(d,s) in enumerate(zip(delta,initial)))
        if mix == 0:
            return individual
    team = tuple(sum(delta[q] for q in range(6) if teams[q]==teams[p]) /
                 sum(initial[q] for q in range(6) if teams[q]==teams[p])
                 for p in range(6))
    if objective_penalty and result['terminated'] and not result['truncated']:
        winner = result['winner']
        if winner not in (0,1):
            raise ValueError('Terminal match must have a valid winner')
        team = tuple(r-objective_penalty*(t!=winner) for r,t in zip(team,teams))
    if mix == 1:
        return team
    return tuple((1-mix)*a + mix*b for a,b in zip(individual,team))


def discounted_returns(rewards, gamma=0.99, bootstrap=0.0):
    """Hand-clock returns, including hands with no action by this seat.

    For shared/mixed objectives, retain subsequent team rewards even after a seat is eliminated.
    For A/B, eliminated seats receive zero subsequent chip deltas.
    For an actual terminal match use bootstrap=0. For truncations, caller must
    explicitly decide how to estimate the continuing value; never assign a win.
    """
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be in [0,1]')
    out = []
    g = float(bootstrap)
    for r in reversed(rewards):
        g = float(r) + gamma*g
        out.append(g)
    return tuple(reversed(out))
