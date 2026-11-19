"""Check both parameter gates without running or weakening the physical model."""
from copy import deepcopy
from pathlib import Path
import unittest
from decision.synaptic_precision import SynapticCircuit
from behavioral.research.final_wang_native import BOUNDS
from tools.w0_sensory_variance_contract import parameter_pair
from tools.w0_sensory_variance_admission import parameters_for_original_guard, worker_overlay, OLD_GUARD, NEW_GUARD


class WorkerAdmission(unittest.TestCase):
    def test_candidate_projection_retains_original_simulator_parameters(self):
        _,candidate=parameter_pair();saved=deepcopy(candidate);base=SynapticCircuit().to_dict()
        for mode in ('data','control'):
            projected=parameters_for_original_guard(candidate,base,mode)
            self.assertEqual(projected,dict(candidate,sensory_event_scale=1.))
            self.assertEqual(candidate,saved)
            self.assertTrue(all(lo<=projected[name]<=hi for name,(lo,hi) in BOUNDS.items()))
            self.assertTrue(all(projected[name]==value for name,value in base.items()
                if name not in {*BOUNDS,'w_minus','effective_w_plus','effective_w_minus'}))

    def test_reference_and_original_anchor_stay_exact(self):
        reference,_=parameter_pair();base=SynapticCircuit().to_dict()
        self.assertIs(parameters_for_original_guard(reference,base,'data'),reference)
        self.assertIs(parameters_for_original_guard(base,base,'anchor'),base)

    def test_changed_scale_never_allowed_for_anchor_or_other_model(self):
        _,candidate=parameter_pair();base=SynapticCircuit().to_dict()
        for source,mode in ((candidate,'anchor'),(dict(candidate,sensory_event_scale=2.),'data'),
                            (dict(candidate,w_plus=1.61),'data'),(dict(candidate,nmda_conductance_scale=1.),'control')):
            with self.assertRaises(ValueError):parameters_for_original_guard(source,base,mode)

    def test_literal_patch_changes_only_the_guard_and_keeps_physical_variable(self):
        source=Path(
            r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart\tools\final_wang_kaggle_gpu.py').read_text(encoding='utf8')
        patched=worker_overlay(source)
        self.assertEqual(patched.replace(NEW_GUARD,OLD_GUARD),source)
        self.assertIn('parameters, row["slots"]',patched)
        with self.assertRaises(ValueError):worker_overlay(patched)


if __name__=='__main__':unittest.main(verbosity=2)
