"""Reproduce the old rejection and preserve every other parameter restriction."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from decision.synaptic_precision import SynapticCircuit
from tools.staged_wang_native_runner import StagedNativeRunner
from tools.w0_sensory_variance_contract import parameter_pair
from tools.w0_sensory_variance_runtime_fix import RegisteredVarianceRunner


class ExactPairAdmission(unittest.TestCase):
    def runner(self):
        runner=RegisteredVarianceRunner.__new__(RegisteredVarianceRunner)
        runner.center=SynapticCircuit().to_dict()
        return runner

    def test_original_rejection_is_reproduced(self):
        ref,candidate=parameter_pair();runner=self.runner()
        self.assertEqual(StagedNativeRunner._checked_parameters(runner,ref),ref)
        with self.assertRaises(ValueError):StagedNativeRunner._checked_parameters(runner,candidate)

    def test_exact_reference_and_candidate_admitted_without_mutation(self):
        for source in parameter_pair():
            saved=deepcopy(source)
            self.assertEqual(self.runner()._checked_parameters(source),saved)
            self.assertEqual(source,saved)

    def test_no_other_parameter_is_newly_free(self):
        for source in parameter_pair():
            for name in source:
                changed=dict(source);changed[name]+=0.0001
                with self.subTest(parameter=name),self.assertRaises(ValueError):
                    self.runner()._checked_parameters(changed)

    def test_wrong_beta_or_missing_extra_boolean_fields_rejected(self):
        ref,candidate=parameter_pair()
        alternatives=[dict(candidate,sensory_event_scale=2.),dict(ref,sensory_event_scale=True),
            dict(candidate,unregistered=1.),{k:v for k,v in candidate.items() if k!='w_minus'}]
        for changed in alternatives:
            with self.assertRaises(ValueError):self.runner()._checked_parameters(changed)

    def test_original_fixed_center_guard_still_operates(self):
        runner=self.runner();runner.center['ampa_decay_ms']=3.
        for source in parameter_pair():
            with self.assertRaises(ValueError):runner._checked_parameters(source)


if __name__=='__main__':unittest.main(verbosity=2)
