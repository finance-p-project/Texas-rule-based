"""Independent actor-critics with optional differentiable team coordination.

No optimizer or learning algorithm is embedded here. PPO can jointly optimize
the three local networks and, for C/D, the central signal network.
"""
import torch
from torch import nn
from torch.distributions import Categorical
from tournament_observation import (
    MODES, LOCAL_DIM, CENTRAL_DIM, SIGNAL_DIM, ACTION_DIM, PolicyInput
)


class LocalActorCritic(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(LOCAL_DIM+SIGNAL_DIM, hidden),
                                  nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, ACTION_DIM)
        self.critic = nn.Linear(hidden, 1)
        # Identical uniform distribution over legal actions at initialization.
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x):
        h = self.body(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class TeamModel(nn.Module):
    def __init__(self, mode, hidden=64):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unknown mode')
        self.mode = mode
        self.hidden = hidden
        self.locals = nn.ModuleList(LocalActorCritic(hidden) for _ in range(1 if mode in ('C','D') else 3))
        self.central = None  # draft: no central coordinator

    def forward(self, index, local, central, mask):
        """Batched tensors for one stable local seat, supports PPO backprop."""
        if index not in (0,1,2):
            raise ValueError('Invalid local agent')
        if not bool(mask.any(dim=-1).all()):
            raise ValueError('Every sample must have a legal action')
        signal = (self.central(central) if self.central is not None else
                  local.new_zeros((*local.shape[:-1], SIGNAL_DIM)))
        logits, value = self.locals[0 if self.mode in ('C','D') else index](torch.cat((local,signal),dim=-1))
        logits = logits.masked_fill(~mask.bool(), float('-inf'))
        return Categorical(logits=logits), value

    def tensors(self, obs: PolicyInput):
        if obs.mode != self.mode:
            raise ValueError('Observation mode must match model')
        device = next(self.parameters()).device
        return (torch.tensor(obs.local,dtype=torch.float32,device=device),
                torch.tensor(obs.central,dtype=torch.float32,device=device),
                torch.tensor(obs.mask,dtype=torch.bool,device=device))

    @torch.no_grad()
    def choose(self, obs: PolicyInput, generator=None):
        """Sample without gradient. Return action slot, log probability, value."""
        dist, value = self(obs.local_index,*self.tensors(obs))
        action = torch.multinomial(dist.probs,1,generator=generator).squeeze(-1)
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    def describe(self):
        return dict(mode=self.mode, local_agents=len(self.locals),
                    local_input=LOCAL_DIM+SIGNAL_DIM, central_input=CENTRAL_DIM if self.central is not None else None,
                    central_signal=SIGNAL_DIM if self.central is not None else 0,
                    hidden=[self.hidden,self.hidden], actions=ACTION_DIM,
                    actor_critic='shared local trunk, separate actor and value heads',
                    parameters=sum(p.numel() for p in self.parameters()))


def hidden_for_capacity(mode, capacity='standard'):
    if mode not in MODES or capacity not in ('standard', 'matched'):
        raise ValueError('Unknown mode or capacity')
    return 79 if capacity == 'matched' and mode in ('A','B','E','F') else 64


def model_from_checkpoint(data, expected_mode=None):
    """Restore architecture from tensor shape; validate metadata if present."""
    mode = data['mode']
    if expected_mode is not None and mode != expected_mode:
        raise ValueError('Checkpoint mode mismatch')
    state = data['model']
    hidden = int(state['locals.0.body.0.weight'].shape[0])
    if 'hidden' in data and data['hidden'] != hidden:
        raise ValueError('Checkpoint hidden width mismatch')
    model = TeamModel(mode, hidden=hidden)
    model.load_state_dict(state, strict=True)
    return model


if __name__ == '__main__':
    import json
    for mode in MODES:
        print(json.dumps(TeamModel(mode).describe(),ensure_ascii=False))
