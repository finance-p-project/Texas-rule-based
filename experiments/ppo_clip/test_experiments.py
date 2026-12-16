"""Verification of checkpoint continuation, equal-budget sampling and result integrity."""

import hashlib
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import holdem_curriculum as common
from run_experiments import (MODES, STATE_FIELDS, freeze_actor, load_checkpoint,
                             parser, read_csv, run, save_checkpoint,
                             shuffled_pool_schedule, train_extra)
import numpy as np


class AdvancedTests(unittest.TestCase):
    def test_checkpoint_preserves_every_optimizer_array_and_rng(self):
        teams = {}
        for mode in MODES:
            team, _, _, _ = common.train(mode, 42, 16, 0, 8, 4, .001, 8, 'ppo')
            teams[mode] = team
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'checkpoint.npz'
            save_checkpoint(path, teams, 42, 8)
            restored = load_checkpoint(path, 42, 8)
            for mode in MODES:
                for original, loaded in zip(teams[mode], restored[mode]):
                    self.assertGreater(original.t, 0)
                    self.assertEqual(original.t, loaded.t)
                    for field in STATE_FIELDS:
                        for a, b in zip(getattr(original,field), getattr(loaded,field)):
                            np.testing.assert_array_equal(a,b)
                            self.assertEqual(a.dtype,b.dtype)
                    np.testing.assert_array_equal(original.shuffle.permutation(50),
                                                  loaded.shuffle.permutation(50))

    def test_balanced_schedule_and_frozen_pool(self):
        self.assertEqual(Counter(shuffled_pool_schedule(50000, 42)), dict.fromkeys(MODES, 12500))
        args = parser().parse_args(['--base','16','--extra','16','--hidden','8',
                                   '--batch-size','4','--snapshot-interval','8'])
        teams = {mode: common.make_team(mode, 42, 8, 'ppo') for mode in MODES}
        pool = {mode: freeze_actor(team, mode, 8) for mode,team in teams.items()}
        old = {mode: [p.copy() for net in team for p in net.params] for mode,team in pool.items()}
        initial = [p.copy() for net in teams['D'] for p in net.params]
        trace = train_extra(teams['D'],'D',pool,42,args,'extra_mix',lambda *a:None)
        self.assertEqual([sum(row[f'opponent_{m}_hands'] for row in trace) for m in MODES],[4]*4)
        for mode,team in pool.items():
            for before, after in zip(old[mode],[p for net in team for p in net.params]):
                np.testing.assert_array_equal(before,after)
                self.assertFalse(after.flags.writeable)
        self.assertTrue(any(not np.array_equal(a,b) for a,b in
                            zip(initial,[p for net in teams['D'] for p in net.params])))

    def test_both_branches_same_card_action_stream(self):
        args = parser().parse_args(['--base','16','--extra','16','--hidden','8',
                                   '--batch-size','4','--snapshot-interval','8'])
        pool = {mode: freeze_actor(common.make_team(mode,42,8,'ppo'),mode,8) for mode in MODES}
        real_play = common.play
        logs = {}
        for phase in ('extra_self','extra_mix'):
            logs[phase] = []
            def capture(left,right,mode_left,mode_right,deal_seed,action_seed,*a,**k):
                logs[phase].append((deal_seed,action_seed))
                return real_play(left,right,mode_left,mode_right,deal_seed,action_seed,*a,**k)
            with patch.object(common,'play',side_effect=capture):
                train_extra(common.make_team('A',42,8,'ppo'),'A',pool,42,args,phase,lambda *a:None)
        self.assertEqual(logs['extra_self'], logs['extra_mix'])

    def test_full_run_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'results'
            flags = ['--base','32','--extra','16','--hidden','8','--batch-size','8',
                     '--snapshot-interval','16','--curve-interval','16','--curve-eval','4',
                     '--eval','8','--reference-eval','8','--seeds','42','43','--out',str(root)]
            run(parser().parse_args(flags+['--stage','base']))
            self.assertFalse((root/'extra_self').exists())
            cp = root/'base'/'seed_42'/'checkpoint.npz'
            digest = hashlib.sha256(cp.read_bytes()).hexdigest()
            run(parser().parse_args(flags+['--stage','all']))
            self.assertEqual(hashlib.sha256(cp.read_bytes()).hexdigest(),digest)
            self.assertEqual(len(read_csv(root/'improvement.csv')),12)
            self.assertEqual(len(read_csv(root/'reference_comparison.csv')),12)
            self.assertEqual(len(read_csv(root/'rankings_all.csv')),12)
            for stage in ('base','extra_self','extra_mix'):
                ranked = read_csv(root/stage/'rankings.csv')
                self.assertEqual(len(ranked),4)
                self.assertAlmostEqual(sum(float(r['mean_bb_per_100']) for r in ranked),0.,places=8)
                refs = read_csv(root/stage/'reference_scores.csv')
                self.assertTrue(all(r['reference_seen_in_extra_training']=='False' for r in refs))
                self.assertTrue(all(r['reference_training_seed']!=r['seed'] for r in refs))
                counts = read_csv(root/stage/'opponent_counts.csv')
                for seed in ['42','43']:
                    for mode in MODES:
                        values = {r['opponent']:int(r['training_hands']) for r in counts
                                  if r['seed']==seed and r['model']==mode}
                        want = {m: (4 if stage=='extra_mix' else
                                   (32 if stage=='base' else 16) if m==mode else 0) for m in MODES}
                        self.assertEqual(values,want)
            first = (root/'improvement.csv').read_bytes()
            run(parser().parse_args(flags+['--stage','all']))
            self.assertEqual(first,(root/'improvement.csv').read_bytes())


if __name__=='__main__':
    unittest.main()
