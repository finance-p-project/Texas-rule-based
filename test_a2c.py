import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import holdem_a2c as h


class A2CTests(unittest.TestCase):
    def test_nstep_bootstrap_terminal_discount_and_no_player_crossing(self):
        values=np.array([1.,2.,3.])
        np.testing.assert_allclose(h.nstep_targets(values,9,1),[2,3,9])
        np.testing.assert_allclose(h.nstep_targets(values,9,2),[3,9,9])
        np.testing.assert_allclose(h.nstep_targets(values,9,2,.9),[.81*3,.9*9,9])
        np.testing.assert_allclose(h.nstep_targets(values,9,5),[9,9,9])
        net=h.make_team('C',42,8,n_steps=1)[0]
        x=np.zeros(h.DIM,np.float32);mask=np.ones(3,bool)
        with patch.object(net,'value',side_effect=lambda x:(None,np.arange(1,len(x)+1,dtype=np.float32))):
            net.record([((x,mask),0)]*3,9)
            net.record([((x,mask),0)],-4)
        np.testing.assert_allclose([t for _,_,t in net.samples],[2,3,9,-4])

    def test_actor_and_critic_full_network_numerical_gradients(self):
        net=h.make_team('A',42,3)[0];rng=np.random.default_rng(9)
        net.params=[rng.normal(0,.1,p.shape) for p in net.params]
        net.value_params=[rng.normal(0,.1,p.shape) for p in net.value_params]
        x=rng.normal(size=(3,h.DIM));mask=np.array([[1,1,0],[0,1,1],[1,0,1]],bool)
        actions=np.array([0,2,0]);targets=np.array([1.,-.2,.3])
        ag,cg,_=net.gradients(x,mask,actions,targets)
        advantage=targets-net.value(x)[1]
        def actor_objective():
            _,p=net.forward(x,mask)
            return np.mean(advantage*np.log(p[np.arange(3),actions]))+net.entropy_coef*np.mean(-(p*np.log(np.maximum(p,1e-30))).sum(1))
        def critic_objective():return -.5*net.value_coef*np.mean((targets-net.value(x)[1])**2)
        for params,grads,objective in [(net.params,ag,actor_objective),(net.value_params,cg,critic_objective)]:
            for param,grad in zip(params,grads):
                for index in {tuple(0 for _ in param.shape),tuple(n-1 for n in param.shape)}:
                    old=param[index];param[index]=old+1e-6;plus=objective()
                    param[index]=old-1e-6;minus=objective();param[index]=old
                    self.assertAlmostEqual(grad[index],(plus-minus)/2e-6,places=7)
        _,p=net.forward(x,mask);self.assertTrue((p[~mask]==0).all())

    def test_real_engine_reward_information_boundaries(self):
        holes=[[2*p,2*p+1] for p in range(6)]
        def inspect(models,dr,ar,epsilon,mode,**kwargs):
            obs=kwargs['encode_observation']
            for pid in range(6):
                x,_=obs(pid,0,[],holes,set(range(6)),[0]*6,[0]*6,0,0,list(range(6)),[None]*6,[1,2])
                self.assertEqual(bool(x[155:].any()),pid>=3)
            return 0,None,0
        with patch('holdem_curriculum.play_hand',side_effect=inspect):
            h.play(h.make_team('A',42,8),h.make_team('B',42,8),'A','B',1,2)
            h.play(h.make_team('C',42,8),h.make_team('D',42,8),'C','D',1,2)
        state=(np.zeros(h.DIM,np.float32),np.ones(3,bool));history=[[(state,1)]]*6
        for mode,expected in [('A',[6,-3,0]),('B',[6,-3,0]),('C',[1,1,1]),('D',[1,1,1])]:
            team=h.make_team(mode,42,8);h.record(team,mode,history,[12,-6,0,-6,0,0])
            self.assertEqual([target for net in team for _,_,target in net.samples],expected)

    def test_snapshot_schedule_preserved_and_no_evaluation_training(self):
        args=h.parser().parse_args(['--train','48','--batch-size','4','--snapshot-interval','8',
            '--curve-interval','7','--curve-eval','2','--eval','2','--hidden','8'])
        calls=[];original=h.play
        def tracked(left,right,*args,**kwargs):
            calls.append(([p.copy() for n in right for p in n.params],right))
            return original(left,right,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch.object(h,'play',side_effect=tracked):
            team,_,_,_=h.train_type('B',42,args,Path(tmp))
            with (Path(tmp)/'train_42_B.csv').open(encoding='utf-8-sig') as f:
                rows=list(__import__('csv').DictReader(f))
        self.assertEqual([int(r['hand']) for r in rows],list(range(4,49,4)))
        for start in range(0,48,8):
            for entry in calls[start:start+8]:
                self.assertIs(entry[1],calls[start][1])
                for a,b in zip(entry[0],calls[start][0]):np.testing.assert_array_equal(a,b)
        self.assertIsNot(calls[0][1],calls[8][1])
        self.assertEqual([net.t for net in team],[12]*3)

    def test_roundtrip_updates_and_run_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=h.parser().parse_args(['--train','32','--batch-size','8','--snapshot-interval','16',
                '--curve-interval','16','--curve-eval','2','--eval','2','--hidden','8','--out',str(Path(tmp)/'run')])
            matches,diag=h.run(args);self.assertEqual(len(matches),16);self.assertEqual(len(diag),24)
            loaded=h.load_policy(args.out/'policy_42.json')
            for mode,team in loaded.items():
                init=h.make_team(mode,42,8)
                for a,b in zip(init,team):
                    self.assertTrue(any(not np.array_equal(x,y) for x,y in zip(a.params,b.params)))
                    self.assertTrue(any(not np.array_equal(x,y) for x,y in zip(a.value_params,b.value_params)))
                original=json.loads((args.out/'policy_42.json').read_text())['teams'][mode]
                for a,b in zip(team,original):
                    for p,k in zip(a.params,('w1','b1','w2','b2')):np.testing.assert_array_equal(p,np.asarray(b['actor'][k],np.float32))
            before=copy.deepcopy(loaded['B'])
            a,behavior=h.evaluate(loaded['B'],loaded['A'],'B','A',4,77)
            b,_=h.evaluate(loaded['B'],loaded['A'],'B','A',4,77);self.assertEqual(a,b)
            for net,old in zip(loaded['B'],before):
                self.assertEqual(net.samples,[])
                for x,y in zip(net.params+net.value_params,old.params+old.value_params):np.testing.assert_array_equal(x,y)
            for row in behavior:
                self.assertLessEqual(row['fold_count'],row['fold_legal'])
                self.assertLessEqual(row['raise_count'],row['raise_legal'])
            self.assertTrue((args.out/'learning_curves.csv').exists())
            with self.assertRaises(FileExistsError):h.run(args)


if __name__=='__main__':unittest.main()
