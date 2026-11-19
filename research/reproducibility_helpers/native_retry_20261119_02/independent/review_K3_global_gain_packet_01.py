"""Independently check the full notebook and effective DATA rates, without API."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'


def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(path):return json.loads(Path(path).read_bytes())


def checked(p):
    actual=pin(p['path']);assert all(actual.get(k)==v for k,v in p.items()),p['path']
    return read(p['path'])


def run(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    r=Path(reg['repo']);b=Path(reg['base_workspace']);a=Path(reg['approved_repo'])
    sys.path.insert(0,str(r))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from tools import collect_shared_half_globalgain as collected
        from tools import shared_half_globalgain_native as native
        from tools import shared_half_globalgain_fixture as fixture
        from tools import adaptive_filtered_wang_gpu as adaptive
        from tools.prepare_shared_K3_half_R3 import support
        doc=checked(reg['deployment']);d=Path(reg['deployment']['path'])
        preparation=read(d.with_name('local_preparation.json'));study=checked(preparation['study'])
        request=doc['request'];native.validate_request(request)
        assert doc['status']=='prepared_local' and not doc['submission_admitted'] and not doc['parents']
        assert 'submission' not in doc and request['repeat_ids']==[0]
        assert request['global_sensory_gain_by_role']=={'reference':1.,'candidate':.5}
        assert request['class_gain_spec_by_role']['reference']==request['class_gain_spec_by_role']['candidate']
        assert request['parameters_by_role']['reference']==request['parameters_by_role']['candidate']
        assert request['parameters_by_role']['reference']['excitatory_tau_ms']==24.
        assert request['correction_proposal_sha256']==study['correction_proposal']['sha256']==native.PROPOSAL_SHA256
        proposal=checked(study['correction_proposal'])
        assert proposal['technical_retry'] is False and proposal['parameter_grid'] is False
        assert proposal['global_sensory_gain_by_role']==request['global_sensory_gain_by_role']
        oldreview=checked(study['parent_tau24_independent_review']);assert oldreview['status']=='passed' and not oldreview['accepted']
        oldbank=checked(oldreview['verified_bank']);oldrecord=oldbank['records'][1]
        assert oldrecord['class_gain_spec']==request['class_gain_spec_by_role']['reference']
        assert oldrecord['intrinsic_parameters']==request['parameters_by_role']['reference']
        half=support(reg['half_support']['path'])
        inputs=half.load_half_export(preparation['candidate_input']['path'])
        assert inputs['identity']==request['input_identity']
        deploy,audit=adaptive.modules(a)
        uploaded=collected.previous.original.rank_one_uploaded_overlay(audit,doc)
        ns,sources,raw_source,arm_source=collected.collector(half)
        expected=ns['expected_overlay'](a,deploy,doc,preparation,inputs)
        assert uploaded.keys()==expected.keys() and all(uploaded[k]==expected[k] for k in expected)
        assert preparation['overlay_hashes']=={k:hashlib.sha256(v).hexdigest() for k,v in uploaded.items()}
        half.verify_half_bootstrap(deploy,doc,uploaded,inputs)
        ns['verify_bootstrap'](deploy,doc,uploaded,inputs)
        assert uploaded['decision/sized_kinetic_validation.py']==fixture.overlay((a/'decision/sized_kinetic_validation.py').read_text(encoding='utf8')).encode()
        for name in ('decision/config.py','decision/synaptic_precision_graph.py','behavioral/research/roshan_native_protocol.py',
                     'behavioral/research/wang_accuracy_dt_stage.py','behavioral/research/control_eligibility.py'):
            assert uploaded[name]==(a/name).read_bytes(),name
        for name,raw in uploaded.items():
            if name.endswith('.py'):compile(raw,name,'exec')
        evidence=np.load(BytesIO(uploaded['candidate_evidence.npy']),allow_pickle=False)
        assert evidence.shape==(540,30,3) and evidence.dtype==np.float64
        assert np.array_equal(evidence,inputs['candidate_evidence'])
        from tools.filtered_wang_native import scale_data_evidence
        spec=request['class_gain_spec_by_role']['reference']
        bin_ratio=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
        base=evidence*np.array(spec['multipliers'],dtype=np.float64)
        base_rates=base*request['input_identity']['gain_hz']*bin_ratio[None,:,None]
        actual_rates={}
        for role,g in (('reference',1.),('candidate',.5)):
            actual=native.scaled_input_evidence(evidence,request,role)
            assert np.array_equal(actual,evidence*g)
            scaled=scale_data_evidence(actual,spec)
            rates=scaled*request['input_identity']['gain_hz']*bin_ratio[None,:,None]
            assert np.array_equal(rates,base_rates*g)
            assert np.isfinite(rates).all() and rates.min()>=0 and rates.max()*.0001<1.
            zero=native.scaled_input_evidence(np.zeros((30,3),dtype=np.float64),request,role)
            assert not zero.any()
            actual_rates[role]=rates
            routed=np.stack([native.route_evidence('data',inputs['original_evidence'][index],index,role,
                native.parent.HeadInputs(request,evidence)) for index in range(540)])
            assert np.array_equal(routed,evidence*g)
            assert native.proof_metadata(request,role,'data')['global_sensory_gain_applied']==g
            assert native.proof_metadata(request,role,'control')['global_sensory_gain_applied']==1.
        assert np.array_equal(actual_rates['candidate']*2,actual_rates['reference'])
        assert 'expected=native.scaled_input_evidence(inputs["candidate_evidence"],request,role)' in raw_source
        assert 'global_sensory_gain=ctx["request"]["global_sensory_gain_by_role"][role]' in sources['collect']
        proto=request['input_identity']['native_protocol']
        assert (proto['stimulus_onset_ms'],proto['stimulus_duration_ms'],proto['threshold_hz'],proto['rate_window_ms'])==(50.,500.,25.,50.)
        assert proto['decision_rule']=='first_strict_threshold_crossing' and proto['rate_dose']=='preserve_expected_events'
        assert request['input_identity']['DT_slope']==1. and request['input_identity']['DT_offset_s']==.59814051609296
        assert request['input_identity']['global_gain']==16. and request['input_identity']['static_q95']==1.0730018794008156
        prior_banks=0
        for bankpath in (b/'output/filtered_wang_fit_20261118_01').rglob('verified_bank.json'):
            if any('test' in x.lower() for x in bankpath.parts):continue
            bank=read(bankpath);prior_banks+=1
            for record in bank.get('records',[]):
                if record.get('intrinsic_parameters')==request['parameters_by_role']['candidate'] and record.get('class_gain_spec')==spec:
                    assert record.get('global_sensory_gain',1.)!=.5,'Prior same model/gain bank requires reconciliation'
        receipt=checked(study['CPU_validation_receipt']);assert receipt['CPU_fixture_passed'] and receipt['GPU_validation_still_required']
        physical=checked(receipt['fixture_report']);assert physical['passed'] and not physical['cpu_cuda_validated']
        assert set(physical['cases'])==fixture.CASES
        for name,params in fixture.target_parameters().items():assert physical['cases'][name]['parameters']==params
        metadata=read(d.with_name('kernel-metadata.json'))
        assert metadata['is_private'] and metadata['enable_gpu'] and not metadata['enable_tpu']
        assert metadata['machine_shape']=='NvidiaTeslaT4' and metadata['dataset_sources']==['yasharkhiabanian/t11-wang-v50-ea1d9ea97b32']
        assert not preparation['raw_human_uploaded'] and not preparation['new_filtered_targets_in_overlays']
        assert preparation['fresh_data_batches']==54
    out=Path(reg['output']);out.mkdir()
    report=dict(schema='independent_complete_K3_global_gain_packet_review_v1',status='passed_local_packet_only',
        reviewed_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(regpath),
        deployment=reg['deployment'],preparation=pin(d.with_name('local_preparation.json')),
        complete_bootstrap_and_embedded_package_match=True,all_uploaded_overlays_exact=True,
        full_DATA_evidence_shape=[540,30,3],effective_DATA_rate_ratio=.5,
        expected_sensory_dose_halved=True,mean_preserving_noise_claimed=False,
        binwise_original_Hz_exactness_claimed=False,discrete_preserve_dose_ratios=[float(bin_ratio.min()),float(bin_ratio.max())],
        class_ratios_intrinsics_clock_DT_mapping_and_head_unchanged=True,
        unchanged_original_neural_equations_and_scheduler=True,exact_zero_preserved=True,
        maximum_step_probability_by_role={k:float(v.max()*.0001) for k,v in actual_rates.items()},
        CPU_fixture_reused_six_cases_eight_isolations=True,mandatory_actual_both_GPU_gates_pending=True,
        prior_bank_metadata_examined=prior_banks,reference_27x13_raw_arrays_must_replay=True,
        new_raw_human_or_targets_uploaded=False,legacy_private_aggregates_skipped=True,
        no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),probabilities=report['maximum_step_probability_by_role'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
