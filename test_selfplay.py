import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import holdem_selfplay as sp


class SelfPlayTests(unittest.TestCase):
    def test_information_boundaries_and_legal_actions(self):
        holes = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
        changed = [h[:] for h in holes]
        changed[1] = [20, 21]  # teammate
        enemy = [h[:] for h in holes]
        enemy[3] = [22, 23]
        def obs(cards, private):
            return sp.encode(0, 0, [], cards, set(range(6)), [0]*6,
                             [0]*6, 0, 0, list(range(6)), [None]*6, [1, 2], private)
        for mode, config in sp.CONFIG.items():
            x, mask = obs(holes, config['private'])
            x2, _ = obs(changed, config['private'])
            x3, _ = obs(enemy, config['private'])
            self.assertEqual(not np.array_equal(x, x2), mode in ('B', 'D'))
            np.testing.assert_array_equal(x, x3)
            _, p = sp.make_team(mode, 1, 8)[0].forward(x, mask)
            self.assertEqual(p[0], 0)
            self.assertAlmostEqual(float(p.sum()), 1)

    def test_reward_and_parameter_sharing(self):
        state = (np.zeros(sp.DIM, np.float32), np.ones(3, bool))
        for mode in sp.CONFIG:
            team = sp.make_team(mode, 1, 8)
            self.assertEqual(len(team), 3 if mode in ('A', 'B') else 1)
            sp.record(team, mode, [[(state, 1)]]*6, [10., -6., -8., 4., 0., 0.])
            rewards = [r for net in team for _, _, r in net.samples]
            np.testing.assert_allclose(rewards, [5., -3., -4.] if mode in ('A','B') else [-4/6]*3)

    def test_frozen_opponent_updates_and_repeatability(self):
        original = sp.play
        opponents = []
        def capture(left, right, *args, **kwargs):
            opponents.append([p.copy() for n in right for p in n.params])
            return original(left, right, *args, **kwargs)
        with patch.object(sp, 'play', side_effect=capture):
            team, initial, trace = sp.train('B', 42, 64, 8, 8, .001, 32)
        for chunk in (opponents[:32], opponents[32:]):
            for entry in chunk:
                for a, b in zip(chunk[0], entry):
                    np.testing.assert_array_equal(a, b)
        self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(opponents[0], opponents[32])))
        for net, old in zip(team, initial):
            self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(net.params, old.params)))
        again, _, _ = sp.train('B', 42, 64, 8, 8, .001, 32)
        for a, b in zip(team, again):
            for p, q in zip(a.params, b.params):
                np.testing.assert_array_equal(p, q)
        self.assertTrue(all(r['parameter_change_l2'] > 0 for r in trace))

    def test_all_modes_update_save_restore_and_frozen_eval(self):
        teams = {}
        for mode in sp.CONFIG:
            team, initial, _ = sp.train(mode, 7, 32, 8, 8, .001, 16)
            for net, old in zip(team, initial):
                self.assertTrue(all(np.isfinite(p).all() for p in net.params))
                self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(net.params,old.params)))
            teams[mode] = team
        args = SimpleNamespace(hidden=8, train=32, batch_size=8, lr=.001, snapshot_interval=16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.json'
            sp.save_policy(path, teams, 7, args)
            loaded = sp.load_policy(path)
            for mode in teams:
                for old, net in zip(teams[mode], loaded[mode]):
                    for a, b in zip(old.params, net.params):
                        np.testing.assert_array_equal(a, b)
            before = sp.snapshot(loaded['B'])
            first = sp.evaluate(loaded['B'], loaded['A'], 'B', 'A', 8, 2000000000)
            self.assertEqual(first, sp.evaluate(loaded['B'], loaded['A'], 'B', 'A', 8, 2000000000))
            for old, net in zip(before, loaded['B']):
                self.assertEqual(net.samples, [])
                for a, b in zip(old.params, net.params):
                    np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
