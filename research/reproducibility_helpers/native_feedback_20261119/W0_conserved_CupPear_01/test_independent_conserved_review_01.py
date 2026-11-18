"""Check conservative-link auditing against scientific failure modes."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

P = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/filtered_wang_fit_20261118_01_independent/review_W0_conserved_CupPear_01.py')
spec=importlib.util.spec_from_file_location('_conservative_review_tests',P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Invariants(unittest.TestCase):
    def test_clipping_conserves_mass_and_nonpair_inputs(self):
        base=np.array([[[.2,.4,1.,2.],[.1,.3,2.,1.]]])
        phi=np.array([[[10.],[-10.]]]);a=np.array([1.])
        x=m.independent_transfer(base,phi,a)
        self.assertTrue(np.array_equal(x,np.array([[[.2,.4,3.,0.],[.1,.3,0.,3.]]])))

    def test_empty_input_does_not_create_pair_drive(self):
        base=np.zeros((3,5,4));phi=np.full((3,5,2),10.)
        for a in [np.ones(2),-np.ones(2)]:
            self.assertTrue(np.array_equal(m.independent_transfer(base,phi,a),base))

    def test_future_feature_change_does_not_change_prefix(self):
        base=np.ones((1,5,4));phi=np.zeros((1,5,2));a=np.ones(2)
        before=m.independent_transfer(base,phi,a)
        phi[:,3:]=10.
        after=m.independent_transfer(base,phi,a)
        self.assertTrue(np.array_equal(before[:,:3],after[:,:3]))

    def test_mass_preservation_does_not_preserve_competing_leader(self):
        base=np.array([[[.1,.8,1.,0.]]]);phi=np.array([[[-.4]]]);a=np.array([1.])
        after=m.independent_transfer(base,phi,a)
        self.assertEqual(m.leaders(base[:,0])[0],2)
        self.assertEqual(m.leaders(after[:,0])[0],1)
        self.assertTrue(np.array_equal(base[...,:2],after[...,:2]))
        self.assertAlmostEqual(float(base.sum()),float(after.sum()))

    def test_mass_loss_is_rejected(self):
        base=np.ones((1,1,4));candidate=base.copy();candidate[...,3]-=.01
        with self.assertRaises(AssertionError):m.check_payload(base,candidate,base,1e-12)

    def test_wrong_conservative_transfer_is_rejected(self):
        base=np.array([[[.1,.2,1.,2.]]]);candidate=base.copy()
        candidate[...,2]+=.1;candidate[...,3]-=.1
        with self.assertRaises(AssertionError):m.check_payload(base,candidate,base,1e-12)

    def test_ties_remain_undecided(self):
        x=np.array([[1.,1.,0.,0.],[0.,0.,1.,0.]])
        self.assertTrue(np.array_equal(m.leaders(x),[-1,2]))

    def test_wrong_class_alignment_is_rejected(self):
        with self.assertRaises(ValueError):
            m.independent_transfer(np.ones((1,2,3)),np.ones((1,2,5)),np.ones(5))


if __name__=='__main__':unittest.main()
