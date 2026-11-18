"""Prelaunch mutation checks for the actual timing builder and raw collector."""
import sys,types,unittest
from pathlib import Path
import numpy as np
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=R.parent/'Multichoice_goal38_approved_c119e37'
sys.path.insert(0,str(R))
from tools import prepare_fixed_half_head_timing as build
from tools import collect_fixed_half_head_timing as collect
from tools import fixed_half_head_timing_fixture as fixture
from tools import review_sized_wang_hosted as sized

class ExecutionContracts(unittest.TestCase):
    def test_real_builder_rewrites_exact_physics_and_sources(self):
        fn,source=build.builder(types.SimpleNamespace())
        self.assertIn('parameters_by_role=worker.parameters_by_role()',source)
        self.assertIn('schema="fixed_half_K3_timing_native_request_v1"',source)
        self.assertIn('half.half_notebook(',source)
        self.assertIn('fixture.overlay(overlays["decision/sized_kinetic_validation.py"]',source)
        self.assertIn('"fixed_half_head_timing_hosted_entry.py"',source)
        self.assertIn('fresh_data_batches=54',source)
        self.assertIn('original_technical_tensor_byte_exact',source)
        self.assertTrue(callable(fn))

    def test_full_collector_keeps_raw_auditor_and_both_target_parameter_roles(self):
        namespace,sources,raw=collect.collector(types.SimpleNamespace(verify_half_bootstrap=lambda *a:None,load_half_export=lambda *a:None))
        self.assertIn('expected=inputs["candidate_evidence"]',raw)
        self.assertNotIn('if role=="candidate" else original',raw)
        self.assertIn('parameters=request["parameters_by_role"][role]',raw)
        self.assertIn('audit.verify_trial(',raw)
        self.assertIn('audit.sized.audit_seed_replay(',raw)
        self.assertIn('len(arm["controls"])==1',raw)
        self.assertIn('verify_half_reference_raw(ctx,archive,results["reference"])',sources['collect'])
        self.assertIn('ctx["request"]["parameters_by_role"][role]',sources['collect'])
        self.assertIn('with target_fixture_scope(audit):',sources['decode_role'])
        self.assertIn('fixed_half_K3_timing_native_stage_v1',sources['verify_stage'])
        self.assertEqual(namespace['BANK_SCHEMA'],'fixed_half_K3_timing_verified_native_bank_v1')

    def test_fixture_retains_original_cases_and_adds_exact_candidate_permutations(self):
        original=(A/'decision/sized_kinetic_validation.py').read_bytes().decode()
        source=fixture.overlay(original)
        module=types.ModuleType('decision._fixed_timing_fixture_test');module.__package__='decision';module.__file__='RAM_fixture.py'
        exec(compile(source,module.__file__,'exec'),module.__dict__)
        cases=module.parameter_cases();self.assertEqual(set(cases),fixture.CASES)
        for name,params in fixture.target_parameters().items():self.assertEqual([p.to_dict() for p in cases[name]],params)
        self.assertIn('cpu_{case_name}_isolated_{slot}.npz',source)
        self.assertIn('for case_name in ("mixed_ab","target_tau24_ab","target_tau24_ba") for slot',source)

    def test_fixture_source_changed_outside_approved_boundary_is_refused(self):
        source=(A/'decision/sized_kinetic_validation.py').read_bytes().decode()+'\n# unknown\n'
        with self.assertRaises(ValueError):fixture.overlay(source)

    def test_old_kinetic_checks_and_raw_parity_are_retained(self):
        fn,source=fixture.verifier(sized)
        self.assertTrue(callable(fn));self.assertIn('"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba"',source)
        self.assertIn('compare_snapshots(load_archive(',source)
        self.assertIn('verify_additional_cases(archive,root,gate,cfg,sized)',source)
        self.assertIn('gate["source_sha256"][name]',source)

    def test_missing_or_wrong_actual_candidate_fixture_refused(self):
        with self.assertRaises(ValueError):fixture.verify_additional_cases(None,'',{'cases':{}},None,None)
        gate={'cases':{k:{} for k in fixture.CASES}}
        for name,params in fixture.target_parameters().items():gate['cases'][name]={'parameters':params}
        gate['cases']['target_tau24_ab']['parameters'][1]=gate['cases']['target_tau24_ab']['parameters'][0]
        with self.assertRaises(ValueError):fixture.verify_additional_cases(None,'',gate,None,None)

    def test_exact_archived_population_and_readout_replay_handles_undefined_NaN(self):
        a={k:np.array([1.,float('nan')]) for k in collect.PHYSICAL_ARRAYS}
        b={k:v.copy() for k,v in a.items()}
        self.assertEqual(set(collect.exact_reference_arrays(a,b)),collect.PHYSICAL_ARRAYS)
        b['pool_counts'][0]=2
        with self.assertRaises(ValueError):collect.exact_reference_arrays(a,b)
        b={k:v.copy() for k,v in a.items()};del b['input_evidence']
        with self.assertRaises(ValueError):collect.exact_reference_arrays(a,b)

    def test_hosted_entry_uses_role_physics(self):
        source=(R/'tools/fixed_half_head_timing_hosted_entry.py').read_text()
        self.assertIn('native.run_stage(request["parameters_by_role"][role]',source)
        self.assertIn('native._pair(seed)',source)
        self.assertIn('native_controls_eligible',source)

if __name__=='__main__':unittest.main()
