"""Check numerical PPO gradients, model changes, new conditions, and complete seed output."""

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import holdem_curriculum as common
from holdem_ppo import CLIP_RATIO, clipped_logit_gradient
from run_ppo import run, read_csv
import numpy as np


class PPOTests(unittest.TestCase):
    def test_clipped_gradient(self):
        logits = np.log([[.4,.3,.3], [.4,.4,.2], [.5,.25,.25],
                         [.2,.5,.3], [.3,.4,.3]])
        actions = np.zeros(5, dtype=int)
        old = np.array([.5,.25,.4,.5,.3])
        advantages = np.array([2,2,2,-2,-2])

        def probabilities(x):
            z = np.exp(x)
            return z / z.sum(axis=1, keepdims=True)

        def objective(x):
            ratio = probabilities(x)[:, 0] / old
            return np.minimum(ratio * advantages,
                              np.clip(ratio, 1-CLIP_RATIO, 1+CLIP_RATIO) * advantages).mean()

        gradient = clipped_logit_gradient(probabilities(logits), actions, old, advantages)
        for i, j in np.ndindex(logits.shape):
            before, after = logits.copy(), logits.copy()
            before[i, j] -= 1e-6
            after[i, j] += 1e-6
            finite_difference = (objective(after) - objective(before)) / 2e-6
            self.assertAlmostEqual(gradient[i, j], finite_difference, places=7)

    def test_zero_warmup_and_actor_critic_updates(self):
        for mode in common.CONFIG:
            real_play = common.play
            meetings = []

            def trace(left, right, mode_left, mode_right, *args, **kwargs):
                meetings.append((mode_right, right, [p.copy() for net in right for p in net.params]))
                return real_play(left, right, mode_left, mode_right, *args, **kwargs)

            with self.subTest(mode=mode), patch.object(common, 'play', side_effect=trace):
                team, initial, _, records = common.train(
                    mode, 42, 24, 0, 8, 4, .001, 8, 'ppo')
                self.assertTrue(all(m[0] == mode for m in meetings))
                self.assertEqual([r['hand'] for r in records], [4,8,12,16,20,24])
                self.assertEqual([r['opponent_snapshot_hand'] for r in records], [0,0,8,8,16,16])
                self.assertIs(meetings[0][1], meetings[7][1])
                for old, frozen in zip(meetings[0][2], meetings[7][2]):
                    np.testing.assert_array_equal(old, frozen)
                for old, final in zip(initial, team):
                    self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(old.params, final.params)))
                    self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(old.value_params, final.value_params)))
                    self.assertTrue(all(np.isfinite(p).all() for p in final.params + final.value_params))

    def test_full_output_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'run'
            args = argparse.Namespace(train=64, warmup=0, eval=8, seeds=[42,43], hidden=8,
                batch_size=8, snapshot_interval=16, lr=.001, eval_seed=2000000000,
                curve_seed=3000000000, curve_interval=32, curve_eval=4, out=path)
            run(args)
            original = (path/'rankings.csv').read_bytes()
            rows = read_csv(path/'matches.csv')
            self.assertEqual(len(rows), 32)
            rank = read_csv(path/'rankings.csv')
            self.assertEqual(len(rank), 4)
            self.assertAlmostEqual(sum(float(r['mean_bb_per_100']) for r in rank), 0.0)
            self.assertTrue((path/'seed_42'/'policy.json').is_file())
            self.assertTrue((path/'behavior.csv').is_file())
            run(args)
            self.assertEqual(original, (path/'rankings.csv').read_bytes())


if __name__ == '__main__':
    unittest.main()
