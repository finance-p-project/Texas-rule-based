"""PPO-Clip for the V3 Hold'em reward and information comparisons."""

from holdem_reinforce import DIM, Policy, adam_ascent, main, train

import numpy as np


CLIP_RATIO = 0.2
UPDATE_EPOCHS = 4
MINIBATCH_SIZE = 512


def clipped_logit_gradient(probabilities, actions, old_probabilities, advantages):
    """Gradient ascent for the clipped surrogate, with masks applied in forward()."""
    rows = np.arange(len(actions))
    ratio = probabilities[rows, actions] / np.maximum(old_probabilities, 1e-8)
    clipped = ((advantages > 0) & (ratio > 1 + CLIP_RATIO)) | (
        (advantages < 0) & (ratio < 1 - CLIP_RATIO)
    )
    gradient = -probabilities.copy()
    gradient[rows, actions] += 1
    scale = np.where(clipped, 0, ratio * advantages) / len(actions)
    return gradient * scale[:, None]


class PPOPolicy(Policy):
    def __init__(self, actor_rng, critic_rng, hidden):
        super().__init__(actor_rng, hidden)
        self.value_params = [
            critic_rng.normal(0, 1 / np.sqrt(DIM), (DIM, hidden)).astype(np.float32),
            np.zeros(hidden, dtype=np.float32),
            np.zeros(hidden, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        ]
        self.value_first = [np.zeros_like(p) for p in self.value_params]
        self.value_second = [np.zeros_like(p) for p in self.value_params]
        self.shuffle = np.random.default_rng(critic_rng.integers(2**32))

    def value(self, features):
        w1, b1, w2, b2 = self.value_params
        hidden = np.tanh(features @ w1 + b1)
        return hidden, hidden @ w2 + b2

    def learn(self, hands, lr):
        if not self.samples:
            return

        states, actions, rewards = zip(*self.samples)
        features = np.stack([state[0] for state in states])
        masks = np.stack([state[1] for state in states])
        actions = np.asarray(actions)
        # V3 gives each action the final hand reward, so the Monte Carlo return is that reward.
        returns = np.asarray(rewards, dtype=np.float32)

        # This policy has stayed fixed throughout the rollout. Snapshot it before
        # these records are reused for several optimization passes.
        _, old_policy = self.forward(features, masks)
        old_probabilities = old_policy[np.arange(len(actions)), actions]
        _, estimates = self.value(features)
        advantages = returns - estimates
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(UPDATE_EPOCHS):
            order = self.shuffle.permutation(len(actions))
            for start in range(0, len(actions), MINIBATCH_SIZE):
                indices = order[start:start + MINIBATCH_SIZE]
                self.update_minibatch(
                    features[indices], masks[indices], actions[indices],
                    old_probabilities[indices], advantages[indices],
                    returns[indices], lr,
                )
        self.samples.clear()

    def update_minibatch(self, features, masks, actions, old_probabilities,
                         advantages, returns, lr):
        hidden, probabilities = self.forward(features, masks)
        logits_grad = clipped_logit_gradient(
            probabilities, actions, old_probabilities, advantages
        )
        actor_grad = (logits_grad @ self.params[2].T) * (1 - hidden**2)
        actor_grads = [
            features.T @ actor_grad, actor_grad.sum(axis=0),
            hidden.T @ logits_grad, logits_grad.sum(axis=0),
        ]

        value_hidden, values = self.value(features)
        value_error = (returns - values) / len(returns)
        critic_grad = (value_error[:, None] * self.value_params[2]) * (1 - value_hidden**2)
        critic_grads = [
            features.T @ critic_grad, critic_grad.sum(axis=0),
            value_hidden.T @ value_error, np.array([value_error.sum()]),
        ]

        self.t += 1
        adam_ascent(self.params, actor_grads, self.m, self.v, self.t, lr)
        adam_ascent(
            self.value_params, critic_grads, self.value_first, self.value_second,
            self.t, lr,
        )


def make_ppo_team(mode, seed, hidden):
    # Keep the actor's initialization identical to V3 for corresponding seats.
    actor_rng = np.random.default_rng(seed)
    critic_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    count = 1 if mode.startswith('central') else 3
    return [PPOPolicy(actor_rng, critic_rng, hidden) for _ in range(count)]


def train_ppo(mode, seed, hands, hidden, batch, lr):
    return train(mode, seed, hands, hidden, batch, lr, make_policies=make_ppo_team)


if __name__ == '__main__':
    main(
        train_team=train_ppo,
        metadata={
            'algorithm': 'ppo',
            'clip_ratio': CLIP_RATIO,
            'update_epochs': UPDATE_EPOCHS,
            'minibatch_size': MINIBATCH_SIZE,
        },
    )
