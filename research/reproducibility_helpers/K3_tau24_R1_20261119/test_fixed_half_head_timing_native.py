"""Contract tests: same evidence, real parameter change, protected old anchors."""
import copy, importlib.util, json, sys, unittest
from pathlib import Path
import numpy as np

BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
APPROVED=REPO.parent/'Multichoice_goal38_approved_c119e37'
sys.path.insert(0,str(REPO))
path=Path(__file__).with_name('fixed_half_head_timing_native.py')
spec=importlib.util.spec_from_file_location('tools.fixed_half_head_timing_native',path)
n=importlib.util.module_from_spec(spec);sys.modules[spec.name]=n;spec.loader.exec_module(n)
export=json.loads((BASE/'output/filtered_wang_fit_20261118_01/shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json').read_bytes())

def request():
    identity=copy.deepcopy(export['identity'])
    return dict(schema=n.REQUEST_SCHEMA,task='3class',mode=n.MODE,accepted=False,repeat_ids=[0],roles=['reference','candidate'],
        input_identity=identity,input_identity_sha256=n.digest(identity),paired_plan_sha256=identity['paired_plan'],
        geometry_sha256=identity['geometry']['geometry_sha256'],protocol_sha256=identity['native_protocol']['protocol_sha256'],
        registration_sha256='a'*64,ref='arminarabi/t11-half-time-offline-test',version_number=1,
        parameters_by_role=n.parameters_by_role(),research_head_status='unqualified_R3_research_head_neutral_tie_SEM_unresolved',
        parent_R3_review_sha256=n.PARENT_REVIEW_SHA256,timing_review_sha256=n.TIMING_REVIEW_SHA256)

class Contracts(unittest.TestCase):
    def setUp(self):self.r=request();self.original=np.ones((30,3));self.candidate=np.full((540,30,3),2.)
    def test_explicit_unqualified_scope(self):self.assertIs(n.validate_request(self.r),self.r)
    def test_reference_and_candidate_receive_identical_half_evidence(self):
        inputs=n.parent.HeadInputs(self.r,self.candidate)
        for role in n.ROLES:
            np.testing.assert_array_equal(n.route_evidence('data',self.original,5,role,inputs),self.candidate[5])
    def test_anchor_stays_original(self):
        inputs=n.parent.HeadInputs(self.r,self.candidate)
        np.testing.assert_array_equal(n.route_evidence('anchor',self.original,5,'technical-anchor',inputs),self.original)
    def test_controls_cannot_be_disguised_as_DATA(self):
        with self.assertRaises(ValueError):n.route_evidence('control',self.original,5,'reference',n.parent.HeadInputs(self.r,self.candidate))
    def test_exact_only_parameter_difference(self):
        a,b=self.r['parameters_by_role'].values()
        self.assertEqual([k for k in a if a[k]!=b[k]],['excitatory_tau_ms']);self.assertEqual((a['excitatory_tau_ms'],b['excitatory_tau_ms']),(20.,24.))
    def test_wrong_physics_or_fake_qualification_rejected(self):
        for field,value in [('research_head_status','qualified_R3_selected_bridge'),('timing_review_sha256','0'*64),('accepted',True),('repeat_ids',[0,1,2])]:
            r=copy.deepcopy(self.r);r[field]=value
            with self.assertRaises(ValueError):n.validate_request(r)
        for field in ('w_plus','inhibitory_tau_ms','excitatory_tau_ms'):
            r=copy.deepcopy(self.r);r['parameters_by_role']['candidate'][field]+=.1
            with self.assertRaises(ValueError):n.validate_request(r)
    def test_commands_cannot_swap_roles_or_change_scaling(self):
        for role in n.ROLES:
            n.validate_command(self.r,role,'data',self.r['parameters_by_role'][role],self.r['input_identity']['class_gain_spec'])
        with self.assertRaises(ValueError):n.validate_command(self.r,'candidate','data',self.r['parameters_by_role']['reference'],self.r['input_identity']['class_gain_spec'])
        with self.assertRaises(ValueError):n.validate_command(self.r,'reference','data',self.r['parameters_by_role']['reference'],n.zero_gain_spec(3))
    def test_anchor_keeps_old_theta0_zero_scaling_and_metadata(self):
        n.validate_command(self.r,'technical-anchor','anchor',self.r['parameters_by_role']['reference'],n.zero_gain_spec(3))
        self.assertEqual(n.proof_metadata(self.r,'technical-anchor','anchor'),n.parent.proof_metadata(n.parent_contract(self.r),'technical-anchor','anchor'))
    def test_role_and_physics_are_in_both_identities(self):
        a=n.head_identity('same',self.r,'reference');b=n.head_identity('same',self.r,'candidate');self.assertNotEqual(a,b)
        for role in n.ROLES:
            p=n.proof_metadata(self.r,role,'data');self.assertTrue(p['head_DATA_applied'])
            self.assertEqual(p['fixed_head_timing_parameters_sha256'],n.digest(self.r['parameters_by_role'][role]))
    def test_all_images_and_fixed_rule_required(self):
        args=(self.r,'candidate',self.r['input_identity']['class_gain_spec'],self.r['parameters_by_role']['candidate'])
        n.validate_stage(*args,[0],'all',[25.])
        for repeats,phase,threshold in [([0],'pilot',[25.]),([0,1,2],'all',[25.]),([0],'all',[20.])]:
            with self.assertRaises(ValueError):n.validate_stage(*args,repeats,phase,threshold)
    def test_overlays_only_change_checked_router_import(self):
        for name,fn,parentfn in [('tools/final_wang_kaggle_gpu.py',n.worker_overlay,n.parent.worker_overlay),('tools/staged_wang_native_runner.py',n.staged_overlay,n.parent.staged_overlay)]:
            source=(APPROVED/name).read_text(encoding='utf8');actual=fn(source);old=parentfn(source)
            self.assertEqual(actual.replace('from tools.fixed_half_head_timing_native import ','from tools.shared_rank_one_wang_native import '),old)
            compile(actual,name,'exec')

if __name__=='__main__':unittest.main()
