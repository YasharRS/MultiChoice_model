"""Check a measured-response proposal engine against independently known cases."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

P=Path(__file__).with_name('propose_native_feedback_01.py')
spec=importlib.util.spec_from_file_location('_feedback_tests',P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Proposal(unittest.TestCase):
    def arrays(self):
        base=np.r_[np.full(20,.9),np.full(20,.8),[.04,-.02,-.01,-.01],.02,0.,0.]
        jac=np.zeros((47,3));jac[:20,0]=-1.;jac[20:40,1]=-1.
        return base,jac

    def test_known_exact_solution_with_zero_sum_bound(self):
        base,jac=self.arrays()
        r,_=m.optimize(base,jac,np.full(20,.89),np.full(20,.79),np.array([.1,.1]),[.05,.05,0.,0.],.4,.02)
        self.assertEqual(r['status'],'bounded_local_proposal_solved_not_native_measured')
        self.assertLess(r['predicted_J'],1e-8)
        self.assertTrue(np.allclose(r['coordinates'],[.01,.01,0.],atol=1e-8))
        self.assertLess(abs(sum(r['class_log_gains'])),1e-15)
        self.assertLessEqual(max(abs(x) for x in r['class_log_gains']),.02+1e-8)

    def test_unrepairable_bias_does_not_emit_candidate(self):
        base,jac=self.arrays();base[40]=.1
        r,_=m.optimize(base,jac,np.full(20,.89),np.full(20,.79),np.array([.1,.1]),[.05,.05,0.,0.],.4,.02)
        self.assertEqual(r['status'],'infeasible_or_failed_primary_local_proposal')
        self.assertNotIn('coordinates',r)

    def test_central_Cow_difference_uses_both_physical_sides(self):
        base=np.zeros(47);plus=[np.full(47,x) for x in [1.,3.,5.]]
        jac=m.response_jacobian(base,plus,np.ones(47),.05)
        self.assertTrue(np.allclose(jac[:,0],20.))
        self.assertTrue(np.allclose(jac[:,1],20.))
        self.assertTrue(np.allclose(jac[:,2],100.))

    def test_invalid_margin_is_rejected(self):
        base,jac=self.arrays()
        with self.assertRaises(AssertionError):
            m.optimize(base,jac,np.full(20,.89),np.full(20,.79),np.array([0.,.1]),[.05,.05,0.,0.],.4,.02)


if __name__=='__main__':unittest.main()
