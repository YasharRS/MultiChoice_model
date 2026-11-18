import importlib.util
from pathlib import Path
import unittest
import numpy as np

path=Path(__file__).with_name('diagnose_K3_half_R3_residual_timing_01.py')
spec=importlib.util.spec_from_file_location('_timing_diagnostic_tests',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class TimingTests(unittest.TestCase):
    def test_exact_physical_event_dose(self):
        scheduled=np.tile([1.,2.,3.],(30,1))*m.DOSE[:,None]
        full,duration=m.time_average(scheduled,5000)
        np.testing.assert_allclose(full,[2.,4.,6.],rtol=0,atol=1e-12)
        self.assertEqual(duration,5000)
        self.assertAlmostEqual(float(np.dot(m.WIDTH,m.DOSE)),10000.)

    def test_prefix_uses_no_future_bins(self):
        evidence=np.zeros((30,3));evidence[10:]=100.
        early,n=m.time_average(evidence,int(m.SHORT[10]))
        np.testing.assert_array_equal(early,np.zeros(3));self.assertGreater(n,0)
        after,_=m.time_average(evidence,int(m.SHORT[11]));self.assertTrue(np.all(after>0))

    def test_zero_and_after_input_do_not_add_stimulation(self):
        schedule=np.ones((30,3))
        p,n=m.time_average(schedule,0);np.testing.assert_array_equal(p,np.zeros(3));self.assertEqual(n,0)
        a,da=m.time_average(schedule,5000);b,db=m.time_average(schedule,30000)
        np.testing.assert_array_equal(a,b);self.assertEqual(da,db)

    def test_overaccurate_modal_choice_keeps_minor_human_responses(self):
        edges=m.desired_edges([.6,.3,.1],[1.,0.,0.],0)
        self.assertEqual([x[0] for x in edges],[1,2])
        np.testing.assert_allclose([x[1] for x in edges],[.3,.1],atol=1e-12,rtol=0)

    def test_undefined_mass_is_not_fabricated_as_unique_choice(self):
        edges=m.desired_edges([.6,.3,.1],[2/3,0.,0.],0)
        unique_mass=2*sum(w for _,w in edges)/3
        self.assertAlmostEqual(unique_mass,2/3-.6)
        self.assertAlmostEqual(unique_mass+1/3,.4)

    def test_no_target_transfer_for_nonexcess_or_exact_match(self):
        self.assertEqual(m.desired_edges([.6,.3,.1],[.6,.3,.1],0),[])
        self.assertEqual(m.desired_edges([.8,.1,.1],[.5,.3,.2],0),[])

if __name__=='__main__':unittest.main()
