import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from holdem_common import Hand, new_deal, play_hand
from holdem_common.bots import RandomBot
from holdem_common.match import duplicate_match
from .model import Team, MODES, DIM, encode, targets, logit_gradient
from . import run


class A2CTest(unittest.TestCase):
    def test_types_and_private_boundary(self):
        hand = Hand(new_deal(random.Random(42)), share=(True, True))
        obs = hand.observe()
        x = encode(obs, False)
        self.assertEqual(x.shape, (DIM,))
        self.assertEqual(x[212:].sum(), 0)
        self.assertEqual(encode(obs, True)[212:].sum(), 4)
        other = copy.deepcopy(obs)
        other['mate_holes'] = {p: (0, 1) for p in obs['teammates']}
        np.testing.assert_array_equal(encode(other, False), x)
        for mode, (shared, reward, private) in MODES.items():
            team = Team(mode)
            self.assertEqual(len(team.actors), 1 if shared else 3)
            self.assertEqual(len(team.critics), len(team.actors))
            self.assertEqual((team.team_reward, team.share), (reward, private))
            self.assertEqual(len({id(n.params[0]) for n in team.actors}), len(team.actors))
        self.assertFalse(np.array_equal(encode(other, True), encode(obs, True)))

    def test_masks_member_routing_and_rng(self):
        team = Team('E')
        obs = Hand(new_deal(random.Random(1)), share=(True, True)).observe()
        member = obs['member']
        team.actors[member].params[3][:] = [-100, 100, -100, -100]
        rng = random.Random(99)
        self.assertEqual(team.act(obs, [False, True, False, False], rng), 1)
        x = encode(obs, True)
        _, p = team.probabilities(x, np.array([True, True, False, False]), member)
        self.assertEqual(p[2:].sum(), 0)
        t = Team('A')
        r1, r2 = random.Random(100), random.Random(100)
        self.assertEqual([t.act(obs, [True]*4, r1) for _ in range(30)],
                         [t.act(obs, [True]*4, r2) for _ in range(30)])

    def test_targets_and_no_cross_player_bootstrap(self):
        np.testing.assert_array_equal(targets(np.arange(7.), 20, n=5), [5, 6, 20, 20, 20, 20, 20])
        np.testing.assert_allclose(targets(np.arange(3.), 8, n=2, gamma=.5), [.5, 4, 8])
        obs = Hand(new_deal(random.Random(2))).observe()
        x, mask = encode(obs, False), np.ones(4, bool)
        for mode in ('A', 'F', 'C'):
            t = Team(mode)
            t.training = True
            t.history = [[(x, mask, 1)] for _ in range(3)]
            t.end_hand(0, {'profit': [12., -4., -2., -6., 0., 0.]})
            if mode == 'A':
                self.assertEqual([s[0][3] for s in t.samples], [6., -2., -1.])
            elif mode == 'F':
                self.assertEqual([s[0][3] for s in t.samples], [1., 1., 1.])
            else:
                self.assertEqual([r[3] for r in t.samples[0]], [1., 1., 1.])

    def test_actor_and_critic_gradients(self):
        t = Team('A', hidden=3)
        r = np.random.default_rng(5)
        x = r.normal(size=(6, DIM)).astype(np.float64)
        a = np.array([0, 1, 2, 3, 0, 1])
        mask = np.ones((6, 4), bool); mask[0, 3] = False
        for net in t.actors+t.critics:
            net.params = [r.normal(0, .05, v.shape) for v in net.params]
        y = r.normal(size=6)
        h, p = t.probabilities(x, mask, 0)
        vh, v = t.critics[0].forward(x)
        adv = y-v[:, 0]
        ag = t.actors[0].grads(x, h, logit_gradient(p, a, adv, .01))
        cg = t.critics[0].grads(x, vh, (.5*adv/6)[:, None])
        def actor_objective():
            _, prob = t.probabilities(x, mask, 0)
            entropy = -(prob*np.log(np.maximum(prob, 1e-30))).sum(1)
            return (adv*np.log(prob[np.arange(6), a])+.01*entropy).mean()
        def critic_objective():
            _, value = t.critics[0].forward(x)
            return -.25*np.square(y-value[:, 0]).mean()
        for net, grads, objective in ((t.actors[0], ag, actor_objective), (t.critics[0], cg, critic_objective)):
            for weight, grad in zip(net.params, grads):
                idx = tuple(0 for _ in weight.shape)
                old = weight[idx]; eps = 1e-6
                weight[idx] = old+eps; plus = objective()
                weight[idx] = old-eps; minus = objective()
                weight[idx] = old
                self.assertAlmostEqual(grad[idx], (plus-minus)/(2*eps), places=6)

    def test_all_six_update_and_save_and_evaluate(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                team = Team(mode, hidden=4); team.training = True
                before = copy.deepcopy([n.params for n in team.actors+team.critics])
                dr, ar, br = random.Random(42), random.Random(43), random.Random(44)
                for i in range(32):
                    if i%2:
                        play_hand((RandomBot(), team), new_deal(dr), (br, ar))
                    else:
                        play_hand((team, RandomBot()), new_deal(dr), (ar, br))
                metrics = team.update(.001)
                self.assertEqual(len(metrics), len(team.actors))
                for old, net in zip(before, team.actors+team.critics):
                    self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(old, net.params)))
                    self.assertTrue(all(np.isfinite(v).all() for v in net.params))
                team.training = False
                saved = team.export()
                restored = Team.restore(json.loads(json.dumps(saved)))
                self.assertEqual(saved, restored.export())
                res = duplicate_match(team, RandomBot(), 12, 1000)
                self.assertEqual(res, duplicate_match(restored, RandomBot(), 12, 1000))
                self.assertEqual(saved, team.export())

    def test_checkpoint_resume_preserves_optimizer_rng_and_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reference, n = run.train(root/'full', 'F', hands=64, provisional=True, batch=16, refresh=32)
            real_atomic = run.atomic
            class Interruption(Exception): pass
            def interrupt(path, data):
                real_atomic(path, data)
                if path.name == 'checkpoint.json' and data['completed'] == 16:
                    raise Interruption()
            with patch.object(run, 'atomic', side_effect=interrupt):
                with self.assertRaises(Interruption):
                    run.train(root/'resume', 'F', hands=64, provisional=True, batch=16, refresh=32)
            resumed, n2 = run.train(root/'resume', 'F', hands=64, provisional=True, resume=True, batch=16, refresh=32)
            self.assertEqual(n, n2)
            self.assertEqual(reference.export(), resumed.export())
            with self.assertRaises(ValueError):
                run.train(root/'resume', 'F', hands=64, provisional=True, resume=True, batch=16, refresh=32)

    def test_budget_and_unapproved_engine_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run.reserve(root, 7_000_000, 'official')
            with self.assertRaises(ValueError):
                run.reserve(root, 1, 'official')
            with patch.object(run, 'engine_merged', return_value=False):
                with self.assertRaises(ValueError):
                    run.train(root/'blocked', 'A')
            self.assertFalse((root/'blocked').exists())


if __name__ == '__main__':
    unittest.main()
