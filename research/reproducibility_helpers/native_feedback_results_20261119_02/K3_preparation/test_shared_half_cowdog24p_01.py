"""Mutation checks for the actual per-role strength and full native contract."""
import copy,json,sys,types,unittest
from pathlib import Path
import numpy as np
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=R.parent/'Multichoice_goal38_approved_c119e37'
sys.path.insert(0,str(R))
from tools import shared_half_cowdog24p_native as n,shared_half_cowdog24p_fixture as f,prepare_shared_half_cowdog24p as b,collect_shared_half_cowdog24p as c
from tools.filtered_wang_native import scale_data_evidence,gain_spec
from tools import review_sized_wang_hosted as sized
EXPORT=B/'output/filtered_wang_fit_20261118_01/shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json'

def request():
    identity=copy.deepcopy(json.loads(EXPORT.read_bytes())['identity'])
    return dict(schema=n.REQUEST_SCHEMA,task='3class',mode=n.MODE,accepted=False,repeat_ids=[0],roles=list(n.ROLES),input_identity=identity,
        input_identity_sha256=n.digest(identity),paired_plan_sha256=identity['paired_plan'],geometry_sha256=identity['geometry']['geometry_sha256'],
        protocol_sha256=identity['native_protocol']['protocol_sha256'],registration_sha256='a'*64,ref='yasharkhiabanian/contract-unit-only',version_number=1,
        parameters_by_role=n.parameters_by_role(),class_gain_spec_by_role=n.class_gain_specs(),
        research_head_status='unqualified_R3_research_head_neutral_tie_SEM_unresolved',parent_R3_review_sha256=n.PARENT_REVIEW_SHA256,
        timing_review_sha256=n.TIMING_REVIEW_SHA256,parent_tau24_review_sha256=n.PARENT_TAU24_REVIEW_SHA256,correction_proposal_sha256=n.PROPOSAL_SHA256,registered_gain_registry_sha256=n.REGISTRY_SHA256)

class GainContracts(unittest.TestCase):
    def setUp(self):self.r=request()
    def test_actual_physics_same_tau24_and_distinct_gains(self):
        n.validate_request(self.r)
        self.assertEqual(self.r['parameters_by_role']['reference'],self.r['parameters_by_role']['candidate'])
        self.assertEqual(self.r['parameters_by_role']['reference']['excitatory_tau_ms'],24.)
        self.assertNotEqual(*self.r['class_gain_spec_by_role'].values())
    def test_wrong_physics_or_strength_not_silently_accepted(self):
        for field in ('w_plus','excitatory_tau_ms','inhibitory_tau_ms'):
            r=copy.deepcopy(self.r);r['parameters_by_role']['candidate'][field]+=.01
            with self.assertRaises(ValueError):n.validate_request(r)
        r=copy.deepcopy(self.r);r['class_gain_spec_by_role']['candidate']=gain_spec([0.,.05],3)
        with self.assertRaises(ValueError):n.validate_request(r)
    def test_no_forged_qualification_grid_or_extra_target_fields(self):
        for field,value in [('accepted',True),('repeat_ids',[0,1,2]),('research_head_status','qualified'),('parent_tau24_review_sha256','0'*64),('human_target',[.2,.3,.5])]:
            r=copy.deepcopy(self.r);r[field]=value
            with self.assertRaises(ValueError):n.validate_request(r)
    def test_role_configuration_controls_actual_runner_scaling(self):
        runner=types.SimpleNamespace(head_inputs=types.SimpleNamespace(request=self.r))
        for role in n.ROLES:
            n.configure_role(runner,role);self.assertEqual(runner.class_gain_spec,self.r['class_gain_spec_by_role'][role])
        with self.assertRaises(ValueError):n.validate_command(self.r,'candidate','data',self.r['parameters_by_role']['candidate'],self.r['class_gain_spec_by_role']['reference'])
    def test_base_identity_is_not_used_as_candidate_actual_gain(self):
        self.assertEqual(self.r['input_identity']['class_gain_spec'],self.r['class_gain_spec_by_role']['reference'])
        with self.assertRaises(ValueError):n.validate_command(self.r,'candidate','data',self.r['parameters_by_role']['candidate'],self.r['input_identity']['class_gain_spec'])
    def test_anchors_keep_original_theta0_and_zero(self):
        n.validate_command(self.r,'technical-anchor','anchor',self.r['input_identity']['intrinsic_parameters'],n.zero_gain_spec(3))
        self.assertEqual(n.head_identity('old',self.r,'technical-anchor',mode='anchor'),'old')
        self.assertEqual(n.proof_metadata(self.r,'technical-anchor','anchor'),n.parent.proof_metadata(n.parent_contract(self.r),'technical-anchor','anchor'))
    def test_DATA_router_keeps_same_base_array_for_both_roles(self):
        original=np.ones((30,3));candidate=np.full((540,30,3),2.);inputs=n.parent.HeadInputs(self.r,candidate)
        for role in n.ROLES:np.testing.assert_array_equal(n.route_evidence('data',original,4,role,inputs),candidate[4])
        np.testing.assert_array_equal(n.route_evidence('anchor',original,4,'technical-anchor',inputs),original)
        with self.assertRaises(ValueError):n.route_evidence('control',original,4,'candidate',inputs)
    def test_zero_input_never_gets_extra_sensory_drive(self):
        for spec in n.class_gain_specs().values():np.testing.assert_array_equal(scale_data_evidence(np.zeros((30,3)),spec),np.zeros((30,3)))
    def test_single_scaling_has_registered_column_ratios(self):
        x=np.arange(90,dtype=float).reshape(30,3)
        old=scale_data_evidence(x,n.class_gain_specs()['reference']);new=scale_data_evidence(x,n.class_gain_specs()['candidate'])
        for col in range(3):
            mask=x[:,col]>0;ratio=new[mask,col]/old[mask,col]
            expected=np.exp(n.class_gain_specs()['candidate']['class_log_gains'][col]-n.class_gain_specs()['reference']['class_log_gains'][col])
            np.testing.assert_allclose(ratio,expected,atol=1e-15,rtol=0)
    def test_proposal_roundoff_does_not_change_a_physical_multiplier(self):
        proposal=json.loads((R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json').read_bytes())
        np.testing.assert_array_equal(np.exp(proposal['candidate_log_gains']),n.class_gain_specs()['candidate']['multipliers'])
    def test_fixed_all_images_clock_and_rule(self):
        args=(self.r,'candidate',self.r['class_gain_spec_by_role']['candidate'],self.r['parameters_by_role']['candidate'])
        n.validate_stage(*args,[0],'all',[25.])
        for repeats,phase,rule in [([0],'pilot',[25.]),([0,1,2],'all',[25.]),([0],'all',[20.])]:
            with self.assertRaises(ValueError):n.validate_stage(*args,repeats,phase,rule)
    def test_physical_and_raw_proofs_bind_both_actual_specs(self):
        self.assertNotEqual(n.head_identity('base',self.r,'reference'),n.head_identity('base',self.r,'candidate'))
        for role in n.ROLES:
            meta=n.proof_metadata(self.r,role,'data');self.assertTrue(meta['head_DATA_applied'])
            self.assertEqual(meta['fixed_head_cowdog24p_class_scaling_sha256'],n.digest(self.r['class_gain_spec_by_role'][role]))
    def test_only_checked_router_import_changes_numerical_overlays(self):
        for name,fn,parent in [('tools/final_wang_kaggle_gpu.py',n.worker_overlay,n.parent.worker_overlay),('tools/staged_wang_native_runner.py',n.staged_overlay,n.parent.staged_overlay)]:
            src=(A/name).read_text(encoding='utf8');actual=fn(src)
            self.assertEqual(actual.replace('from tools.shared_half_cowdog24p_native import ','from tools.shared_rank_one_wang_native import '),parent(src));compile(actual,name,'exec')
    def test_six_cases_include_both_actual_tau24_circuits(self):
        source=f.overlay((A/'decision/sized_kinetic_validation.py').read_bytes().decode())
        module=types.ModuleType('decision._cowdog24p_fixture_unit');module.__package__='decision';module.__file__='RAM_fixture.py'
        exec(compile(source,module.__file__,'exec'),module.__dict__);cases=module.parameter_cases()
        self.assertEqual(set(cases),f.CASES)
        self.assertEqual([x.to_dict() for x in cases['target_tau24_pair']],[self.r['parameters_by_role'][x] for x in n.ROLES])
        self.assertIn('"target_tau24_pair") for slot',source)
    def test_missing_or_wrong_actual_fixture_is_rejected(self):
        with self.assertRaises(ValueError):f.verify_additional_cases(None,'',dict(cases={}),None,None)
        gate=dict(cases={name:{} for name in f.CASES})
        for name,params in f.target_parameters().items():gate['cases'][name]={'parameters':params}
        gate['cases']['target_tau24_pair']['parameters'][0]['excitatory_tau_ms']=20.
        with self.assertRaises(ValueError):f.verify_additional_cases(None,'',gate,None,None)
    def test_full_raw_and_both_identity_layers_use_role_strength(self):
        raw,source,arm,arm_source=c.actual_role_core()
        self.assertIn('request["class_gain_spec_by_role"][role]',source);self.assertIn('request["class_gain_spec_by_role"][role]',arm_source)
        self.assertIn('audit.verify_trial(',source);self.assertIn('audit.sized.audit_seed_replay(',source)
        self.assertTrue(callable(raw) and callable(arm))
    def test_collector_retains_tau20_and_neutral_comparisons_and_actual_replay(self):
        ns,sources,raw,arm=c.collector(types.SimpleNamespace(verify_half_bootstrap=lambda *a:None,load_half_export=lambda *a:None))
        self.assertIn('same_half_tau20_R0=compare(',sources['collect']);self.assertIn('archived_original_neutral_R0=compare(',sources['collect'])
        self.assertIn('class_gain_spec_by_role',sources['collect']);self.assertIn('verify_half_reference_raw(ctx,archive',sources['collect'])
        self.assertIn('attestation["enable_tpu"] is False',sources['intake']);self.assertEqual(ns['BANK_SCHEMA'],'fixed_half_K3_cowdog24p_verified_native_bank_v1')
    def test_builder_declares_real_model_and_strengths(self):
        fn,source=b.builder(types.SimpleNamespace());self.assertTrue(callable(fn))
        self.assertIn('class_gain_spec_by_role=worker.class_gain_specs()',source)
        self.assertIn('fixed_half_K3_cowdog24p_native_request_v1',source);self.assertIn('shared_half_cowdog24p_hosted_entry.py',source)


class CowDogIdentificationChecks(unittest.TestCase):
    def test_Horse_actual_multiplier_is_unchanged(self):
        specs=n.class_gain_specs()
        self.assertEqual(specs['reference']['multipliers'][2],specs['candidate']['multipliers'][2])
        self.assertLess(specs['candidate']['multipliers'][0],specs['reference']['multipliers'][0])
        self.assertGreater(specs['candidate']['multipliers'][1],specs['reference']['multipliers'][1])
    def test_bootstrap_repair_accepts_only_the_documented_reporting_accessor(self):
        old='prefix "recommended": report["recommended"] suffix'
        self.assertEqual(c.patch_expected_bootstrap(old),'prefix "recommended": report.get("recommended") suffix')
        with self.assertRaises(AssertionError):c.patch_expected_bootstrap('unrelated bootstrap')


class RegisteredFloatChecks(unittest.TestCase):
    def test_actual_Linux_one_ULP_recomputation_cannot_change_a_physical_multiplier(self):
        from unittest.mock import patch
        from tools import registered_cowdog24_gain_contract as contract
        from tools import filtered_wang_native as base
        exp=np.exp
        def linux_exp(values):
            values=np.asarray(values)
            output=exp(values)
            return np.where(values==-.01,float.fromhex('0x1.fae7cfd2b9cfdp-1'),output)
        with patch.object(base.np,'exp',linux_exp):
            self.assertEqual(contract._ORIGINAL([-.01,.06],3)['multipliers'][0],float.fromhex('0x1.fae7cfd2b9cfdp-1'))
            actual=n.class_gain_specs()['candidate']
            self.assertEqual(actual['multipliers'][0].hex(),'0x1.fae7cfd2b9cfep-1')
            n.validate_request(request())
            base.validate_gain_spec(actual,3)
            bad=copy.deepcopy(actual);bad['multipliers'][0]=float.fromhex('0x1.fae7cfd2b9cfdp-1')
            with self.assertRaises(ValueError):base.validate_gain_spec(bad,3)
    def test_undeclared_coordinate_vectors_keep_original_strict_behavior(self):
        from tools import registered_cowdog24_gain_contract as contract
        from tools import filtered_wang_native as base
        self.assertEqual(base.gain_spec([.123,-.031],3),contract._ORIGINAL([.123,-.031],3))
    def test_registry_hash_is_part_of_the_full_request_identity(self):
        value=request();value['registered_gain_registry_sha256']='0'*64
        with self.assertRaises(ValueError):n.validate_request(value)

if __name__=='__main__':unittest.main()
