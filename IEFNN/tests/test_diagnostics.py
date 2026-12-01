import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from iefnn import IEFNN
from demo import simulate, make_stream, export, phase_times, DRIFTS
from interpretability import snapshot, membership_curve, readable_snapshot, consequent_consistency


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=simulate(n=240,seed=42,budget=5,checkpoint_every=10)

    def test_fixed_birth_variance(self):
        X,y,_=make_stream(240,42)
        m=IEFNN(sigma0=.6).fit(X[:40],y[:40]); m._birth(X[41],'test')
        np.testing.assert_allclose(m.rules[-1].var,np.full(m.d,.36))

    def test_snapshot_is_independent_and_readable(self):
        X,y,_=make_stream(240,42); m=IEFNN().fit(X[:40],y[:40]); names=['a','b','c']
        s=snapshot(m,names,np.zeros(3),np.ones(3)); before=json.dumps(s)
        m.learn_one(X[41],int(y[41])); self.assertEqual(json.dumps(s),before)
        self.assertEqual(len(readable_snapshot(s)),len(s['rule_ids']))
        for r in s['premises']:
            self.assertAlmostEqual(float(membership_curve(r['center'][0],r['sigma'][0],r['center'][0])),1.)

    def test_matrices(self):
        for s in self.data['checkpoints']:
            D=np.array(s['raw_distance']); S=np.array(s['similarity']); B=np.array(s['display_distinguishability'])
            np.testing.assert_allclose(S,np.exp(-D)); np.testing.assert_allclose(B,1-S)
            C=np.array(s['consequent_consistency']); np.testing.assert_allclose(C,C.T)
            np.testing.assert_allclose(C,consequent_consistency([r['consequent'] for r in s['premises']]))
            np.testing.assert_allclose(C.diagonal(),1); self.assertTrue(((C>=0)&(C<=1)).all())

    def test_cards_and_checkpoint_alignment(self):
        data=self.data
        self.assertEqual([s['t'] for s in data['checkpoints']],[c['t'] for c in data['local_cards']])
        for card in data['local_cards']:
            np.testing.assert_allclose(np.sum([r['contribution'] for r in card['rules']],axis=0),card['scores'])
            self.assertEqual(card['prediction'],np.argmax(card['scores']))
            self.assertAlmostEqual(sum(r['responsibility'] for r in card['rules']),1.)
            self.assertTrue(all(v>=0 and np.isfinite(v) for v in card['conditional_score_variance']))
        self.assertEqual(set(data['snapshots']),{'before','during','after'})

    def test_metrics_and_events(self):
        s=self.data['summary']; C=np.array(s['confusion']); E=np.array(s['overlap_conditioned_confusion'])
        self.assertEqual(C.sum(),s['evaluated']); self.assertAlmostEqual(C.trace()/C.sum(),s['accuracy'])
        np.testing.assert_allclose(E.diagonal(),0.); self.assertTrue((E>=0).all())
        self.assertTrue(all(r['rules']<=s['max_rules'] for r in self.data['history']))
        self.assertTrue(all(r['premise_change_db'] is None or r['premise_change_db']>=0 for r in self.data['trajectory']))

    def test_all_drift_scenarios_and_export(self):
        for drift in DRIFTS:
            X,y,reg=make_stream(200,2,drift)
            times=phase_times(200,40,reg,drift)
            self.assertEqual(len(times),3); self.assertTrue(all(40<=t<200 for t in times))
        with TemporaryDirectory() as tmp:
            export(self.data,Path(tmp),figures=False)
            self.assertTrue((Path(tmp)/'final_rules.txt').exists())
            self.assertEqual(json.loads((Path(tmp)/'summary.json').read_text())['accuracy'],self.data['summary']['accuracy'])
            self.assertTrue((Path(tmp)/'checkpoints.json').exists())

if __name__=='__main__': unittest.main()
