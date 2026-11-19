"""Reject a feasible but nonoptimal proposal as well as infeasible points."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
P=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/filtered_wang_fit_20261118_01_independent/review_W0_native_feedback_01.py')
spec=importlib.util.spec_from_file_location('_dual_review_tests',P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Dual(unittest.TestCase):
    def certificate(self,u):
        x=np.zeros(47);x[0]=u;c=np.zeros(47);c[0]=1.
        return m.certificate(np.empty((0,47)),np.empty(0),x,c,.02)
    def test_known_optimum_has_dual_certificate(self):
        r=self.certificate(-.02)
        self.assertAlmostEqual(r['primal'],-.02)
        self.assertAlmostEqual(r['dual'],-.02)
    def test_nonoptimal_feasible_point_rejected(self):
        with self.assertRaises(AssertionError):self.certificate(0.)
    def test_infeasible_point_rejected(self):
        with self.assertRaises(AssertionError):self.certificate(-.03)

if __name__=='__main__':unittest.main()
