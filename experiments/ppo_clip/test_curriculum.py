"""Regression tests for curriculum reward, observations and stage transition."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import holdem_curriculum as h
import numpy as np


class CurriculumTests(unittest.TestCase):
    def test_model_structure_and_reward(self):
        self.assertEqual([len(h.make_team(m, 42, 8)) for m in h.CONFIG], [3, 3, 1, 1])
        history = [[(None, 0)] for _ in range(6)]
        profit = [12, -6, 0, -6, 0, 0]
        for mode, expected in [('A', [6, -3, 0]), ('B', [6, -3, 0]),
                               ('C', [1, 1, 1]), ('D', [1, 1, 1])]:
            team = h.make_team(mode, 42, 8)
            h.record(team, mode, history, profit)
            actual = [sample[2] for net in team for sample in net.samples]
            self.assertEqual(actual, expected)

    def test_information_access(self):
        holes = [[2*p, 2*p+1] for p in range(6)]
        def inspect(models, dr, ar, epsilon, mode, **kwargs):
            obs = kwargs['encode_observation']
            for pid in range(6):
                x, mask = obs(pid, 0, [], holes, set(range(6)), [0]*6,
                              [0]*6, 0, 0, list(range(6)), [None]*6, [1, 2])
                expected = set(sum([holes[j] for j in range(6)
                                    if j//3 == pid//3 and j != pid], []))
                observed = {int(i % 52) for i in np.flatnonzero(x[155:])}
                self.assertEqual(observed, expected if pid >= 3 else set())
                self.assertEqual(set(np.flatnonzero(x[:52])), set(holes[pid]))
                self.assertEqual(mask.tolist(), [False, True, True])
            return 0, None, 0
        with patch.object(h, 'play_hand', side_effect=inspect):
            for left, right in [('A', 'B'), ('C', 'D')]:
                h.play(h.make_team(left, 42, 8), h.make_team(right, 42, 8),
                       left, right, 1, 2)

    def test_stage_continuity_and_frozen_opponent(self):
        for algo in ('ppo', 'reinforce'):
            with self.subTest(algorithm=algo):
                calls = []
                actual_play = h.play
                def traced(left, right, mode_left, mode_right, *args, **kwargs):
                    calls.append((left, right, mode_right,
                                  [p.copy() for net in left for p in net.params],
                                  [p.copy() for net in right for p in getattr(net, 'params', [])]))
                    return actual_play(left, right, mode_left, mode_right, *args, **kwargs)
                with patch.object(h, 'play', side_effect=traced):
                    team, initial, warm, trace = h.train('B', 42, 23, 7, 8, 4, .001, 8, algo)
                self.assertEqual([r['hand'] for r in trace], [4,7,11,15,19,23])
                self.assertEqual([r['opponent_snapshot_hand'] for r in trace], ['', '', 7,7,15,15])
                self.assertTrue(all(c[0] is team for c in calls))
                self.assertTrue(all(c[2]=='random' for c in calls[:7]))
                self.assertTrue(all(c[2]=='B' for c in calls[7:]))
                for a,b,c in zip(calls[7][3], calls[7][4], [p for net in warm for p in net.params]):
                    np.testing.assert_array_equal(a,b)
                    np.testing.assert_array_equal(b,c)
                self.assertIs(calls[7][1], calls[14][1])
                self.assertIsNot(calls[14][1], calls[15][1])
                for a,b in zip(calls[7][4], calls[14][4]):
                    np.testing.assert_array_equal(a,b)
                for a,b in zip(calls[15][3], calls[15][4]):
                    np.testing.assert_array_equal(a,b)
                self.assertGreater(sum(r['parameter_change_l2'] for r in trace), 0)
                self.assertTrue(all(net.t > 0 for net in team))

    def test_real_engine_roundtrip_and_evaluation(self):
        for algo in ('ppo', 'reinforce'):
            with self.subTest(algorithm=algo), tempfile.TemporaryDirectory() as tmp:
                args = argparse.Namespace(train=24, warmup=8, algorithm=algo, eval=4,
                    seeds=[42], eval_seed=2000000000, hidden=8, batch_size=4,
                    snapshot_interval=8, lr=.001, out=Path(tmp)/'run')
                matches, diagnostics = h.run(args)
                self.assertEqual(len(matches), 16)
                self.assertEqual(len(diagnostics), 36)
                teams = h.load_policy(args.out/'policy_42.json')
                before = [p.copy() for t in teams.values() for n in t for p in n.params]
                first = h.evaluate(teams['B'], teams['D'], 'B', 'D', 4, args.eval_seed)
                second = h.evaluate(teams['B'], teams['D'], 'B', 'D', 4, args.eval_seed)
                self.assertEqual(first, second)
                for a,b in zip(before, [p for t in teams.values() for n in t for p in n.params]):
                    np.testing.assert_array_equal(a,b)
                lookup = {(r['row'],r['column']):r['team_bb_per_100'] for r in matches}
                for a in h.CONFIG:
                    for b in h.CONFIG:
                        if a!=b:
                            self.assertEqual(lookup[a,b], -lookup[b,a])
                with self.assertRaises(FileExistsError):
                    h.run(args)


if __name__ == '__main__':
    unittest.main()
