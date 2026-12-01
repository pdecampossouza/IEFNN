import unittest
import numpy as np
from iefnn import IEFNN, Rule, bhattacharyya, transform
from demo import make_stream


class ModelTests(unittest.TestCase):
    def test_distance_and_transform(self):
        a=Rule(1,np.array([0.]),np.array([1.]))
        b=Rule(2,np.array([2.]),np.array([1.]))
        self.assertAlmostEqual(bhattacharyya(a,b),.5)
        self.assertEqual(bhattacharyya(a,a),0)
        np.testing.assert_allclose(transform(np.array([.2,.9]),np.array([1.,0.])),[.2,.5])

    def setup_model(self,**kwargs):
        X,y,_=make_stream(240,42)
        return IEFNN(**kwargs).fit(X[:40],y[:40])

    def test_prequential_and_state_invariants(self):
        X,y,_=make_stream(250,7)
        m=IEFNN(max_rules=5).fit(X[:50],y[:50])
        for x,label in zip(X[50:],y[50:]):
            v=m.V.copy(); p=m.P.copy(); t=m.t
            c=m.explain_one(x)
            self.assertEqual(c['prediction'],m.predict_one(x))
            np.testing.assert_array_equal(m.V,v); np.testing.assert_array_equal(m.P,p); self.assertEqual(m.t,t)
            np.testing.assert_allclose(np.sum([r['contribution'] for r in c['rules']],axis=0),c['scores'])
            self.assertAlmostEqual(sum(r['responsibility'] for r in c['rules']),1.)
            m.learn_one(x,int(label)); L=len(m.rules)
            self.assertTrue(1<=L<=5); self.assertEqual(m.V.shape,(L,2)); self.assertEqual(m.P.shape,(2,L,L))
            self.assertEqual(len(set(a.id for a in m.rules)),L)
            self.assertTrue(np.isfinite(m.V).all()); self.assertTrue(np.isfinite(m.P).all())
            np.testing.assert_allclose(m.P,m.P.transpose(0,2,1),atol=1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(m.P).min(),-1e-8)
            self.assertTrue(all((a.var>=1e-5).all() for a in m.rules))
        self.assertTrue(0<=m.diagnostics(X[-50:])['coverage']<=1)

    def test_single_rule_coverage_and_merge_bookkeeping(self):
        m=self.setup_model(max_rules=1)
        a=m.rules[0]; x=a.center+100*np.sqrt(a.var)
        m._coverage_repair(x)
        self.assertGreaterEqual(np.exp(m._geometry(x)[1].max()),m.epsilon-1e-12)
        self.assertEqual(m.events[-1]['event'],'dilate')
        old_id=a.id; old_v=m.V[0].copy()
        m._add(a.center,a.var,reason='test')
        self.assertEqual(m.P.shape,(2,2,2))
        self.assertTrue(m._merge(0,1,'test'))
        self.assertEqual(m.rules[0].id,old_id)
        np.testing.assert_allclose(m.V[0],old_v)
        self.assertEqual(m.P.shape,(2,1,1))

    def test_shrink_and_prune_when_merge_cap_fails(self):
        m=self.setup_model(max_rules=1,tau_d=3.)
        a=m.rules[0]; a.center=np.zeros(m.d); a.var=np.ones(m.d)
        x=np.zeros(m.d); x[0]=4.
        m._add(x,np.ones(m.d),reason='test')
        before=bhattacharyya(*m.rules)
        self.assertFalse(m._merge(0,1,'test'))
        m._separate()
        self.assertEqual(m.events[-1]['event'],'shrink')
        self.assertGreater(bhattacharyya(*m.rules),before)
        m._budget()
        self.assertEqual(len(m.rules),1); self.assertEqual(m.P.shape,(2,1,1))
        self.assertEqual(m.events[-1]['event'],'prune')


if __name__=='__main__': unittest.main()
