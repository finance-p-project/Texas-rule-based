import unittest,random,numpy as np
from .adapter import Team,adapt,play,legacy_last_raise
from .features import encode_observation,MODES
from holdem_common.engine import Hand,new_deal
from holdem_common.bots import BOTS
from holdem_common.match import duplicate_match

class Fake:
    def choose(self,x,legal,rng):
        assert x.shape==(338,) and np.isfinite(x).all()
        return rng.choice(list(legal)),('fake',)

class AdapterTests(unittest.TestCase):
    def test_privacy_and_shape(self):
        for share in (False,True):
            h=Hand(new_deal(random.Random(42)),share=(share,share))
            o=h.observe();v=adapt(o,o['legal'])
            self.assertEqual(sum(x is not None for x in v['holes']),3 if share else 1)
            self.assertTrue(np.isfinite(encode_observation(v,8)).all())
            self.assertEqual(encode_observation(v,8).shape,(338,))
    def test_short_allin_last_raise(self):
        o=dict(street=0,order=list(range(6)),history=[(3,0,2,7),(4,0,2,24),(5,0,2,96),(0,0,3,100)])
        self.assertEqual(legacy_last_raise(o),72)
    def test_training_paths(self):
        for m,(_,share,_) in MODES.items():
            r=play([Fake()]*6,[share]*6,random.Random(42),random.Random(43),2,True)
            self.assertAlmostEqual(sum(r['profit']),0)
            self.assertEqual(sum(map(len,r['paths'][:3])),r['counts'][0].sum())
            self.assertTrue(all(len(x)==0 for x in r['paths'][3:]))
    def test_official_eval(self):
        team=Team([Fake()],False,2)
        for name,bot in BOTS.items():
            r=duplicate_match(team,bot(),10,1000)
            self.assertEqual(r['deals'],10)
            self.assertTrue(np.isfinite(r['bb100']))
if __name__=='__main__':unittest.main()
