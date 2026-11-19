"""Independently check the old fixed-head quarter-gain native choices, without DT refitting."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,math,statistics,time

OLD=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making')
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
OUT=O/'best_raw_archive_legacy_candidate_proofs_01'
RUN=OLD/'work/kaggle_parallel_vision/20261031t201300z-native-gain-20261102t134730z'

def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def read(p):return json.loads(Path(p).read_bytes())

def checked(value):
    assert pin(value['path'])['sha256']==value['sha256'],value['path']
    return read(value['path'])

def main():
    cpu=time.process_time();assert not OUT.exists();OUT.mkdir()
    bankpath=RUN/'verified_01/comparison.json';bank=read(bankpath)
    assert pin(bankpath)['sha256']=='b2687e8f39a2f6e4411917d4406364c887ad78b17af37fcfcef4ded9fd6530dd'
    assert bank['status']=='verified' and bank['schema']=='native_gain_K4_full_Wang_R1_bank_v1'
    candidates=[r for r in bank['candidates'] if r['context']=='source_1'];assert len(candidates)==1
    candidate=candidates[0];setting=candidate['candidate'];assert candidate['readout_eligible'] is True
    assert candidate['native_paths']==720 and candidate['native_repeats_per_image']==1
    assert setting['mapping_sha256']=='1a61eb185a030485e0344bbcbfd90dcbc48c0ca11caf3e22063a79418137b2ea'
    endpoints=Path(candidate['endpoint_path']);assert pin(endpoints)['sha256']==candidate['endpoint_sha256']
    rows=[json.loads(line) for line in endpoints.read_text().splitlines()]
    target=read(O/'4class/target.json');assert len(rows)==720
    assert {(r['index'],r['repeat']) for r in rows}=={(img,0) for img in target['image_ids']}
    manifestpath=Path(bank['jobs_manifest']);assert pin(manifestpath)['sha256']==bank['jobs_manifest_sha256']
    manifest=read(manifestpath);job=[r for r in manifest['jobs'] if r['kernel_slug']==rows[0]['physical_native_path']['ref']][0]
    jobproof=[r for r in bank['jobs'] if r['ref']==job['kernel_slug']][0]
    assert jobproof['status']=='verified' and not jobproof['errors'] and jobproof['readout_eligible']
    assert job['human_data_uploaded'] is False and job['raw_human_records_included'] is False
    assert job['human_supervised_connector'] is True
    design=job['native_gain_design'];assert design['native']['neurons_per_circuit']==2000
    assert design['intervention']['effective_task_gain']==2. and design['intervention']['input_window_ms']==[50.,1050.]
    assert design['native']['dt_ms']==.1 and design['native']['dtype']=='float64' and design['native']['method']=='euler'
    assert jobproof['sensory_reconstruction']['actual_evidence_recomputed']
    assert not jobproof['sensory_reconstruction']['diagnostic_probabilities_used_as_input']
    assert not jobproof['sensory_reconstruction']['own_context_held_human_outcomes_used']
    assert all(v['passed'] and not v['errors'] for v in jobproof['independent_gpu_parity'].values())
    anchor=jobproof['old_native_anchor_verification'];assert anchor['status']=='verified'
    assert anchor['actual_spike_checks']['passed'] and all(anchor['actual_spike_checks']['checks'].values())
    assert jobproof['parallel_native_verification']['status']=='verified'
    metadata=Path(job['directory'])/'kernel-metadata.json';meta=read(metadata)
    assert meta['is_private'] is True and meta['enable_gpu'] is True
    assert job['private_patch_input']['is_private'] is True
    actual_physical=set();groups=defaultdict(list)
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    assert jobproof['decision_readout']==policy
    for r in rows:
        assert r['task']=='4class' and r['candidate']=='native-gain-source_1' and r['setting']==setting
        assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
        assert r['threshold_hz']==20. and r['readout_rule']==policy['rule'] and r['readout_dwell_ms']==50.
        assert r['readout_margin_hz']==0. and r['readout_gate_fraction']==0.
        assert r['split']=='test_noisy' and r['repeat']==0 and r['slot']==r['expected_slot']
        assert type(r['choice']) is int and -1<=r['choice']<4 and (r['choice']>=0)+int(r['tie'])+int(r['timeout'])==1
        assert all(math.isfinite(v) and v>=0 for v in r['input_mean_hz'])
        if r['choice']>=0:assert math.isfinite(r['L_s']) and r['L_s']>=0 and math.isfinite(r['gap_hz']) and r['gap_hz']>=0
        physical=r['physical_native_path'];assert physical['ref']==job['kernel_slug'] and physical['version']==1
        assert physical['seed']==r['native_seed']==2026110201 and physical['slot']==r['slot'] and physical['batch']==r['batch']
        identity=(physical['ref'],physical['version'],physical['batch'],physical['slot']);assert identity not in actual_physical
        actual_physical.add(identity)
        batch=job['native_plan']['batches'][r['batch']];item=batch['items'][r['slot']]
        assert batch['setting']==setting and batch['phase']==r['phase']
        assert all(item[key]==r[key] for key in ['index','source_id','label','noise_level','split','repeat','expected_slot'])
        groups[r['noise_level'],r['label']].append(r)
    errors=[];jsds=[];biases=[0.]*4;cells=[]
    for c in target['cells']:
        part=groups[c['noise_level'],c['label']];assert len(part)==36
        count=Counter(r['choice'] if r['choice']>=0 else 4+int(r['timeout']) for r in part)
        response=[count[i]/36 for i in range(6)]
        accuracy=response[c['label']];error=accuracy-c['choice'][c['label']]
        mid=[(p+q)/2 for p,q in zip(c['choice'],response)]
        jsd=.5*sum(p*math.log2(p/m) for dist in (c['choice'],response) for p,m in zip(dist,mid) if p>0)
        jsds.append(jsd);errors.append(abs(error))
        for label in range(4):biases[label]+=(response[label]-c['choice'][label])/20
        cells.append(dict(label=c['label'],noise_level=c['noise_level'],model_response=response,
                          human_accuracy=c['choice'][c['label']],model_accuracy=accuracy,
                          raw_native_paths=36,accuracy_residual=error))
    metrics=dict(accuracy_MAE=statistics.fmean(errors),choice_JSD=statistics.fmean(jsds),
                 max_response_bias=max(map(abs,biases)),class_response_biases=biases,
                 ties=sum(r['tie'] for r in rows),timeouts=sum(r['timeout'] for r in rows))
    assert abs(metrics['accuracy_MAE']-.050386798658857465)<1e-12
    trainpath=OLD/'work/pooled_human_fit_20261101/native_gain_TRAIN_review_01.json';train=read(trainpath)
    assert train['status']=='verified_closed_negative_single_factor' and train['native_bank']['sha256']==pin(bankpath)['sha256']
    training=[r for r in train['checked'] if r['context']=='source_1'][0];assert not training['eligible']
    oldmaps=[]
    for family in ['parametric','histogram']:
        p=OLD/f'work/pooled_human_fit_20261101/native_link_observers_01/source/source_1/reference/{family}.json'
        oldmaps.append(dict(family=family,source=pin(p),scope='same older reference/readout family; transfer to quarter-gain head, not candidate-specific calibration'))
    report=dict(schema='legacy_K4_source1_quartergain_raw_native_proof_recheck_v1',status='passed',
        source=pin(__file__),bank=pin(bankpath),endpoints=pin(endpoints),jobs_manifest=pin(manifestpath),local_private_metadata=pin(metadata),
        target=pin(O/'4class/target.json'),candidate=candidate,metrics=metrics,class_noise_cells=cells,
        complete_coverage=True,single_fixed_head_for_all720=True,one_fixed_setting=True,image_specific_weights=False,
        actual_repeats=[0],native_N=2000,dt_ms=.1,method='Euler',dtype='float64',input_window_ms=[50.,1050.],policy=policy,
        native_controls_eligible=True,CPU_CUDA_and_parallel_proofs_passed=True,old_image_spike_anchor_exact=True,
        raw_native_choices_not_probabilistic_decoder=True,source_input_synthetic=False,raw_human_upload_declared=False,
        local_notebook_private_true=True,source_patch_private_true=True,fresh_server_privacy_claim=False,
        head_supervision='human TRAIN responses within original source_1 context; common weights applied to all720',
        original_TRAIN_review=pin(trainpath),original_source1_TRAIN_qualification=training,
        confidence_observer_fitted_for_this_quartergain_candidate=False,possible_frozen_reference_maps=oldmaps,
        current500ms_DT_clock_not_applied=True,new_DT_or_confidence_fit=False,
        archived_raw_arrays_not_replayed_again_here=True,previous_verified_proofs_checked_and_bound=True,
        retrospective_accuracy_winner_is_not_accepted_model=True,accepted=False,final_identity_locked=False,
        no_new_fits=True,no_new_native_runs=True,no_API=True,goal_remains_paused=True,CPU_seconds=time.process_time()-cpu)
    out=OUT/'proof.json';out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(proof=pin(out),metrics=metrics,TRAIN_eligible=False,eligible_contexts=train['eligible_contexts'])))

if __name__=='__main__':main()
