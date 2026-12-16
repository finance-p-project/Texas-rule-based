import unittest, math
import torch
from pr11_draft import Match, DraftHand, play
from tournament_observation import encode, PUBLIC_DIM
from tournament_models import TeamModel
from opponent_pool import FixedBot

class DraftTests(unittest.TestCase):
    def test_initial_and_allin(self):
        m=Match(42); h=m.hand; p=h.actor; o=encode(m,'B')
        self.assertEqual(o.actions[2],('raise',7)); self.assertEqual(o.actions[3],('raise',100)); self.assertEqual(sum(h.stacks)+sum(h.contributed),600)
        h.step(*o.actions[3]); o=encode(m,'B'); self.assertEqual(o.mask,(True,True,False,False))
        while not h.done: h.step(*encode(m,'B').actions[1])
        self.assertEqual(len(h.board),5); self.assertTrue(math.isclose(sum(h.stacks),600))
    def test_information(self):
        m=Match(42)
        for mode in 'ABCDEF':
            o=encode(m,mode); shared=o.local[PUBLIC_DIM+52:]
            self.assertEqual(sum(shared),4 if mode in 'BDE' else 0)
            self.assertEqual(len(TeamModel(mode).locals),1 if mode in 'CD' else 3)
        s=Match(42,True)
        self.assertEqual(m.hand._hole,s.hand._hole); self.assertEqual(m.hand.dealer,s.hand.dealer); self.assertEqual(m.player_ids,s.player_ids); self.assertEqual(m.teams,tuple(1-t for t in s.teams))
    def test_fractional_split(self):
        m=Match(42); h=m.hand
        h.board=['Tc','Jc','Qc','Kc','Ac']; h._hole=[['2d','3d'],['4d','5d'],['6d','7d'],['8d','9d'],['Td','Jd'],['Qd','Kd']]
        h.contributed=[3,3,3,3,3,2]; h.stacks=[100-x for x in h.contributed]; h.folded=[False,False,False,True,True,True]; h._finish()
        self.assertAlmostEqual(h.payouts[0],17/3); self.assertAlmostEqual(sum(h.stacks),600)
    def test_rollouts(self):
        torch.set_num_threads(1)
        for mode in 'ABCDEF':
            model=TeamModel(mode)
            for i in range(20):
                samples,delta=play(model,FixedBot('random'),i)
                self.assertTrue(-300-1e-8<=delta<=300+1e-8)
                self.assertTrue(all(math.isfinite(s[4]) for s in samples))
if __name__=='__main__': unittest.main()
