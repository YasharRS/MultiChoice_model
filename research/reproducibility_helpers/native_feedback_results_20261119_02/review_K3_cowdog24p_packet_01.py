"""Read-only independent admission of the concrete fixed-half timing notebook.

No job submission, remote access, fitting, generated numerical data, or history
change. The worker's future GPU controls and all raw result gates remain pending.
"""
import hashlib,importlib.util,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
A=R.parent/'Multichoice_goal38_approved_c119e37'
I=B/'output/filtered_wang_fit_20261118_01_independent'
D=B/'work/K3_cowdog24pp_R1_01/yasharkhiabanian/t11-cowdog24pp-7186ccf48ed9/deployment.json'
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
import numpy as np
from tools import collect_shared_half_cowdog24p as collected
from tools import shared_half_cowdog24p_native as native
from tools import shared_half_cowdog24p_fixture as fixture
from tools import adaptive_filtered_wang_gpu as adaptive
from tools.prepare_shared_K3_half_R3 import support

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(p):
    actual=pin(p['path']);assert all(actual.get(k)==v for k,v in p.items()),p['path']
    return read(p['path'])

def main():
    cpu,wall=time.process_time(),time.monotonic();out=I/'K3_cowdog24p_packet_review_01.json';assert not out.exists()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        doc=read(D);preparation=read(D.with_name('local_preparation.json'));request=doc['request'];study=checked(preparation['study'])
        assert doc['status']=='prepared_local' and not doc['submission_admitted'] and 'submission' not in doc and not doc['parents']
        assert request['ref']=='yasharkhiabanian/t11-cowdog24pp-7186ccf48ed9' and request['repeat_ids']==[0]
        native.validate_request(request)
        failed=read(B/'work/K3_cowdog24_R1_01/yasharkhiabanian/t11-cowdog24-b0e8e6d99ed2/deployment.json')['request']
        assert json.dumps(request['class_gain_spec_by_role'],sort_keys=True)==json.dumps(failed['class_gain_spec_by_role'],sort_keys=True)
        assert request['parameters_by_role']==failed['parameters_by_role'] and request['input_identity']==failed['input_identity']
        for role in ('reference','candidate'):
            assert np.asarray(request['class_gain_spec_by_role'][role]['multipliers'],dtype=np.float64).tobytes()==np.asarray(failed['class_gain_spec_by_role'][role]['multipliers'],dtype=np.float64).tobytes()
        assert request['registered_gain_registry_sha256']==native.REGISTRY_SHA256
        a,b=request['parameters_by_role']['reference'],request['parameters_by_role']['candidate']
        assert a==b==native.parameters_by_role()['reference'] and a['excitatory_tau_ms']==24.
        assert request['class_gain_spec_by_role']==native.class_gain_specs()
        prior_tau24=checked(study['parent_tau24_independent_review']);assert prior_tau24['status']=='passed' and not prior_tau24['accepted']
        assert request['parent_tau24_review_sha256']==study['parent_tau24_independent_review']['sha256']
        assert request['research_head_status']=='unqualified_R3_research_head_neutral_tie_SEM_unresolved'
        parent=checked(study['parent_R3_independent_review']);assert parent['status']=='passed' and not parent['bridge_dual_reference_qualified']
        prior=checked(parent['verified_bank'])
        assert prior['input_manifest']['sha256']==preparation['candidate_input']['sha256']
        assert Path(prior['input_manifest']['path']).resolve()==Path(preparation['candidate_input']['path']).resolve()
        half=support(B/'output/filtered_wang_fit_20261118_01_independent/half_rank_one_preparation_01/half_rank_one_support_01.py')
        inputs=half.load_half_export(preparation['candidate_input']['path'])
        deploy,audit=adaptive.modules(A)
        uploaded=collected.previous.original.rank_one_uploaded_overlay(audit,doc)
        namespace,sources,raw_source,arm_source=collected.collector(half)
        expected=namespace['expected_overlay'](A,deploy,doc,preparation,inputs)
        assert uploaded.keys()==expected.keys() and all(uploaded[k]==expected[k] for k in expected)
        assert preparation['overlay_hashes']=={k:hashlib.sha256(v).hexdigest() for k,v in uploaded.items()}
        half.verify_half_bootstrap(deploy,doc,uploaded,inputs)
        namespace['verify_bootstrap'](deploy,doc,uploaded,inputs)
        assert request['class_gain_spec_by_role']['reference']['multipliers'][2]==request['class_gain_spec_by_role']['candidate']['multipliers'][2]
        # Prevent accidentally sending a point already present under any true
        # measured3class bank. A hit requires identity reconciliation first.
        examined=[]
        for bank_path in (B/'output/filtered_wang_fit_20261118_01').rglob('verified_bank.json'):
            if any('test' in part.lower() for part in bank_path.parts):continue
            previous=read(bank_path)
            if 'records' not in previous:continue
            examined.append(str(bank_path))
            for row in previous['records']:
                assert not(row.get('intrinsic_parameters')==request['parameters_by_role']['candidate'] and row.get('class_gain_spec')==request['class_gain_spec_by_role']['candidate']), 'Prior matching physical gain point needs identity reconciliation'
        for name in ('decision/config.py','decision/synaptic_precision_graph.py','behavioral/research/roshan_native_protocol.py','behavioral/research/wang_accuracy_dt_stage.py','behavioral/research/control_eligibility.py'):
            assert uploaded[name]==(A/name).read_bytes(),name
        assert uploaded['decision/sized_kinetic_validation.py']==fixture.overlay((A/'decision/sized_kinetic_validation.py').read_bytes().decode()).encode()
        for name,raw in uploaded.items():
            if name.endswith('.py'):compile(raw,name,'exec')
        from io import BytesIO
        evidence=np.load(BytesIO(uploaded['candidate_evidence.npy']),allow_pickle=False)
        assert evidence.shape==(540,30,3) and np.array_equal(evidence,inputs['candidate_evidence'])
        for role in ('reference','candidate'):
            row=native.route_evidence('data',inputs['original_evidence'][0],0,role,native.parent.HeadInputs(request,evidence))
            assert np.array_equal(row,evidence[0])
            native.validate_command(request,role,'data',request['parameters_by_role'][role],request['class_gain_spec_by_role'][role])
        from tools.filtered_wang_native import scale_data_evidence
        weights=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
        for role in ('reference','candidate'):
            spec=request['class_gain_spec_by_role'][role]
            scaled=scale_data_evidence(evidence,spec)
            assert np.array_equal(scaled,evidence*np.asarray(spec['multipliers']))
            assert np.array_equal(scale_data_evidence(np.zeros((30,3)),spec),np.zeros((30,3)))
            assert np.isfinite(scaled).all() and scaled.min()>=0 and abs(sum(spec['class_log_gains']))<1e-12
            assert (scaled*request['input_identity']['gain_hz']*weights[None,:,None]).max()*.0001<1.
        assert 'request["class_gain_spec_by_role"][role]' in raw_source and 'request["class_gain_spec_by_role"][role]' in arm_source
        proto=request['input_identity']['native_protocol']
        assert proto['stimulus_duration_ms']==500. and proto['stimulus_onset_ms']==50.
        assert proto['threshold_hz']==25. and proto['rate_window_ms']==50.
        assert proto['rate_dose']=='preserve_expected_events' and proto['decision_rule']=='first_strict_threshold_crossing'
        assert request['input_identity']['DT_slope']==1 and request['input_identity']['DT_offset_s']==.59814051609296
        assert request['input_identity']['class_gain_spec']['class_log_gains']==[0.,.05,-.05]
        assert np.all(np.isfinite(evidence)) and np.min(evidence)>=0
        forbidden={'subject_id','human_counts','human_probabilities','human_targets','choice_targets','individual_ids'}
        def keys(v):
            if isinstance(v,dict):return set(v)|set().union(*(keys(x) for x in v.values()))
            if isinstance(v,list):return set().union(*(keys(x) for x in v))
            return set()
        assert not (keys(request)&forbidden)
        metadata=read(D.with_name('kernel-metadata.json'))
        assert metadata['is_private'] and metadata['enable_gpu'] and metadata['machine_shape']=='NvidiaTeslaT4'
        assert metadata['dataset_sources']==['yasharkhiabanian/t11-wang-v50-ea1d9ea97b32'] and not metadata['kernel_sources']
        technical=checked(study['CPU_validation_receipt']);assert technical['CPU_fixture_passed'] and technical['GPU_validation_still_required']
        physical=checked(technical['fixture_report']);assert physical['passed'] and not physical['cpu_cuda_validated']
        assert set(physical['cases'])==fixture.CASES
        for name,params in fixture.target_parameters().items():assert physical['cases'][name]['parameters']==params
        assert preparation['fresh_data_batches']==54 and not preparation['raw_human_uploaded'] and not preparation['new_filtered_targets_in_overlays']
    result=dict(schema='fixed_half_K3_cowdog24p_concrete_packet_review_v1',status='passed_local_packet_only',reviewed_at=datetime.now(timezone.utc).isoformat(),
        reviewer=pin(__file__),deployment=pin(D),preparation=pin(D.with_name('local_preparation.json')),study=preparation['study'],
        authenticated_parent_R3_review=study['parent_R3_independent_review'],CPU_validation_receipt=study['CPU_validation_receipt'],
        complete_bootstrap_and_embedded_package_match=True,Horse_physical_multiplier_bit_unchanged=True,
        prior_bank_metadata_files_examined=len(examined),prior_duplicate_point_found=False,
        exact_failed_attempt_input_physics_and_multiplier_bytes_preserved=True,strict_registered_gain_contract=True,
        all_uploaded_overlays_exact=True,overlay_files=len(uploaded),original_equations_and_readout_unchanged=True,
        same_canonical_half_DATA_for_both_arms=True,physical_parameters_unchanged_at_tau24=True,actual_effective_class_gain_spec_by_role=request['class_gain_spec_by_role'],
        actual_input_weights_changed_and_explicit=True,base_identity_is_not_full_effective_model_identity=True,
        full_images=540,actual_DATA_paths_required=1080,matched_repeat0_seed_and_slots=True,
        candidate_CPU_CUDA_cases_required=sorted(fixture.CASES),CPU_fixture_passed=True,GPU_fixture_pending=True,
        raw_collector_rebuilt_and_byte_exact_reference_replay_required=True,DATA_neuron_rasters_claimed=False,
        technical_anchor_raster_gates_retained=True,head_qualification_forged=False,raw_human_rows_or_new_targets_in_overlay=False,
        legacy_private_capsule_aggregates='Old capsule still contains legacy aggregates skipped by the authenticated bootstrap; no new targets/subject rows uploaded.',
        generated_raw_core_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),generated_arm_identity_sha256=hashlib.sha256(arm_source.encode()).hexdigest(),
        generated_collector_functions_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
        remote_submission_allowed_only_after_fresh_quota_source_absence_and_storage_admission=True,
        remote_submissions=0,accepted=False,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    with out.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(review=pin(out),status=result['status'],CPU_seconds=result['process_CPU_seconds'])))

if __name__=='__main__':
    def guard(event,args):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('Packet reviewer forbids network')
    sys.addaudithook(guard);main()
