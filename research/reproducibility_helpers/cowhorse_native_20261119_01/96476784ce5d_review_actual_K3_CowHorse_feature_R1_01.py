"""Independent raw/scalar review of the fixed-tau24 shared-strength intervention.

Replays the pinned full native auditor; independently rebuilds human targets,
R1 stream coverage, all endpoint costs, point guards and physical replay arrays.
No fitting, new simulation, API, history mutation or acceptance authority.
"""
import argparse,hashlib,importlib.util,json,math,os,statistics,sys,time
from datetime import datetime,timezone
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=Path(__file__).resolve().parent
FINAL=O/'K3_CowHorse_feature_finalizer_01'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
OFFSET=.59814051609296
sys.path.insert(0,str(R))

def raw(p):
    p=Path(p).resolve();return Path('\\\\?\\'+str(p) if os.name=='nt' and not str(p).startswith('\\\\?\\') else p).read_bytes()
def read(p):return json.loads(raw(p))
def pin(p):
    p=Path(p).resolve();d=raw(p);return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(proof):
    assert pin(proof['path'])['sha256']==proof['sha256'],('Changed pin',proof['path'])
    return read(proof['path'])
def module(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12),(a,b)

def validate_R1_rows(rows,target,identity,plan):
    assert plan['repeats'][0]['repeat']==0 and plan['repeats'][0]['seed']==2026110201
    expected={item['index']:(2026110201,slot) for batch in plan['repeats'][0]['batches']
        for slot,item in enumerate(batch['items'] if isinstance(batch,dict) else batch) if item is not None}
    assert set(expected)==set(range(540)) and len(rows)==540
    assert {(r['repeat'],r['index']) for r in rows}=={(0,i) for i in range(540)}
    for r in rows:
        assert (r['native_seed'],r['slot'])==expected[r['index']]
        assert r['total_neurons']==3000 and r['geometry_sha256']==identity['geometry']['geometry_sha256']
        assert r['native_protocol_sha256']==identity['native_protocol']['protocol_sha256']
        assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
        assert r['choice'] in (-1,0,1,2) and type(r['tie']) is bool and type(r['timeout']) is bool
        assert not(r['tie'] and r['timeout']) and ((r['choice']>=0)==(not(r['tie'] or r['timeout'])))
        if r['choice']>=0:assert math.isfinite(r['L_s']) and r['L_s']>=0
    return True

def point_comparison(left,right):
    deltas={g:left['metrics'][g]-right['metrics'][g] for g in GUARDS}
    return dict(J_delta=left['J']-right['J'],guard_deltas=deltas,
        all_five_point_guards_nonworse=all(x<=1e-12 for x in deltas.values()),
        actual_R1_J_improved=left['J']<right['J']-1e-12)

def compare_stored_comparison(left,right):
    close(left['J_delta'],right['J_delta'])
    for g in GUARDS:close(left['guard_deltas'][g],right['guard_deltas'][g])
    for name in ('all_five_point_guards_nonworse','actual_R1_J_improved'):assert left[name]==right[name]

def physical_replay(ctx,archive,bank,np):
    # Separate array enumeration/comparison rather than trusting the producer flag.
    from behavioral.research.final_wang_native import load_archive
    oldreview=checked(checked(ctx['preparation']['study'])['parent_tau24_independent_review'])
    oldbank=checked(oldreview['verified_bank']);olddep=checked(oldbank['deployment'])
    remote=dict(ref=olddep['job']['kernel_slug'],version=1,owner=olddep['job']['account'],job=olddep['job']['job'])
    previous,_=ctx['audit'].complete_inventory(oldbank['inventory']['path'],Path(oldbank['deployment']['path']).parent,remote)
    oldid=oldbank['records'][1]['physical_trial_identity'];newid=bank['records'][0]['physical_trial_identity']
    keys=('pool_counts','time_ms','input_evidence','gain_hz','class_log_gains','class_multipliers','choice',
          'crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz','tie','timeout','pre_stimulus_crossing')
    total=0
    for batch in range(27):
        paths=[f'wang_fit/native/trials/{identity}/repeat-00/batch-{batch:04d}/' for identity in (oldid,newid)]
        proofs=[read(archive0.verified[path+'verified.json']) for archive0,path in zip((previous,archive),paths)]
        arrays=[load_archive(archive0.verified[path+proof['activity']]) for archive0,path,proof in zip((previous,archive),paths,proofs)]
        for key in keys:
            a,b=(np.asarray(v[key]) for v in arrays)
            assert a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a,b,equal_nan=True),(batch,key)
            total+=a.size
    return dict(batches=27,array_comparisons=27*len(keys),scalar_elements_compared=total,
        all_population_counts_inputs_and_raw_readouts_exact=True,per_neuron_DATA_rasters_claimed=False)

def run(regpath):
    reg=read(regpath)
    assert reg['local_readonly_diagnostic_only'] and reg['no_new_parameter_or_mapping_selection']
    assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    life=module(reg['lifecycle']['path'],'_tau24_readonly_lifecycle')
    runtime=read(FINAL/'runtime.json')
    assert runtime['status']=='native_R1_bank_verified_pending_independent_review' and not life.pid_alive(runtime['pid'])
    cpu,wall=time.process_time(),time.monotonic();out=Path(reg['output']);assert not out.exists()
    helper=module(reg['scalar_helper']['path'],'_verified_K3_scalar_arithmetic')
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from threadpoolctl import threadpool_limits
        collected=module(reg['collector']['path'],'_registered_exact_metadata_recovery')
        from tools.prepare_shared_K3_half_R3 import support
        with threadpool_limits(limits=1):
            completion=read(FINAL/'completion_record.json');bank=checked(completion['native_bank'])
            assert bank['schema']=='shared_K3_cowhorse_pair_verified_native_bank_v1' and bank['accepted'] is False
            sealed=checked(bank['deployment']);assert sealed['job']['kernel_slug']==reg['exact_ref']
            assert sealed['submission']['version_number']==1 and bank['deployment']==reg['submitted_deployment']
            params=sealed['request']['parameters_by_role']
            assert params['reference']==params['candidate']
            assert sealed['request']['global_sensory_gain_by_role']=={'reference':1.,'candidate':1.}
            assert (params['reference']['excitatory_tau_ms'],params['candidate']['excitatory_tau_ms'])==(24.,24.)
            from tools.shared_K3_cowhorse_pair_native import class_gain_specs
            assert sealed['request']['class_gain_spec_by_role']==class_gain_specs()
            registry=checked(reg['registered_gain_registry'])
            assert sealed['request']['registered_gain_registry_sha256']==reg['registered_gain_registry']['sha256']
            assert sealed['request']['class_gain_spec_by_role']['candidate']['coordinates']==[0.,.05]
            assert sealed['request']['class_gain_spec_by_role']['candidate']['multipliers'][2]==sealed['request']['class_gain_spec_by_role']['reference']['multipliers'][2]
            assert registry['fixed_specs'][1]==sealed['request']['class_gain_spec_by_role']['reference']
            assert registry['fixed_specs'][1]==sealed['request']['class_gain_spec_by_role']['candidate']
            from tools.shared_K3_cowhorse_pair_support import paired_support
            half=paired_support(support(reg['half_support']['path']),reg['pair_input_manifest']['path']);ns,_,_,_=collected.collector(half)
            ctx=ns['intake'](Path(reg['approved_repo']),Path(bank['deployment']['path']))
            archive,inventory=ctx['audit'].complete_inventory(bank['inventory']['path'],Path(bank['deployment']['path']).parent,ctx['remote'])
            assert inventory['sha256']==bank['inventory']['sha256']
            ns['verify_stage'](archive,ctx)
            target,clock,refs,_=ns['references'](ctx);assert clock['DT_offset_s']==OFFSET and clock['DT_slope']==1.
            humans=helper.human_rebuild(target)
            actual={};proofs=[];records={r['role']:r for r in bank['records']}
            assert set(records)=={'reference','candidate'}
            for role in ('reference','candidate'):
                result=ns['decode_role'](ctx,archive,role)
                rows=checked(records[role]['endpoints']);assert rows==result['rows'] and len(result['proof_names'])==29
                assert records[role]['intrinsic_parameters']==params[role] and records[role]['repeat_ids']==[0]
                assert records[role]['global_sensory_gain']==sealed['request']['global_sensory_gain_by_role'][role]
                assert records[role]['effective_head_identity']==sealed['request']['correction_input_identity']['roles'][role]
                assert records[role]['physical_trial_identity']==result['physical_trial_identity']
                validate_R1_rows(rows,target,ctx['inputs']['identity'],ctx['inputs']['plan'])
                actual[role]=helper.manual_score(target,rows,OFFSET);helper.compare_score(actual[role],checked(records[role]['score']))
                proofs.extend(result['proof_names'])
            assert records['reference']['physical_trial_identity']!=records['candidate']['physical_trial_identity']
            assert checked(records['reference']['endpoints'])==refs['working']['rows']
            neutral=helper.manual_score(target,refs['original_neutral']['rows'],OFFSET)
            helper.compare_score(neutral,checked(bank['archived_original_neutral_R0_score']))
            tau20=helper.manual_score(target,refs['half_tau20']['rows'],OFFSET)
            helper.compare_score(tau20,checked(bank['archived_half_tau20_R0_score']))
            comparisons={}
            for role in actual:
                comparisons[role]=dict(paired_working_reference=point_comparison(actual[role],actual['reference']),
                    archived_original_neutral_R0=point_comparison(actual[role],neutral),
                    same_half_tau20_R0=point_comparison(actual[role],tau20))
                for name,comparison in comparisons[role].items():compare_stored_comparison(comparison,records[role]['comparisons'][name])
            replay=physical_replay(ctx,archive,bank,np)
            assert len(proofs)==len(set(proofs))==58
            seconds=0.
            for name in proofs:
                proof=read(archive.verified[name]);a,b=proof['native_start'],proof['native_end']
                assert math.isfinite(a) and math.isfinite(b) and 0<=a<=b
                seconds+=b-a
            cost=checked(bank['cost_ledger'])
            assert math.isclose(seconds,cost['native_device_seconds'],rel_tol=0,abs_tol=1e-8),'Device interval sum differs beyond float summation roundoff'
            paths=read(bank['inventory']['path'])['files'];assert all(x['backup_status'] in ('downloaded','verified') for x in paths)
            for item in paths:
                # complete_inventory has independently rehashed each file above.
                assert item['name'] in archive.verified
            candidate=actual['candidate'];working=actual['reference'];cp=comparisons['candidate']
            dual=all(cp[name]['all_five_point_guards_nonworse'] and cp[name]['actual_R1_J_improved'] for name in cp)
            HH=candidate['metrics']['accuracy_mae']<=target['margins']['accuracy'] and candidate['metrics']['DT_mean_mae_s']<=target['margins']['DT']
    result=dict(schema='independent_actual_K3_CowHorse_feature_pair_R1_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
        source=pin(__file__),scalar_helper=reg['scalar_helper'],registration=pin(regpath),completion_record=pin(FINAL/'completion_record.json'),
        verified_bank=completion['native_bank'],human_rebuild=humans,images_per_arm=540,DATA_paths=1080,repeats=[0],masterseed=2026110201,
        full_raw_auditor_replayed_per_role=True,target_specific_CPU_CUDA_and_saved_isolation_cases_replayed=True,
        raw_auditor_is_pinned_reused_implementation=True,independent_reference_array_comparison=replay,
        files_rehashed=len(paths),inventory_bytes=sum(archive.verified[item['name']].stat().st_size for item in paths),
        effective_head_identities=sealed['request']['correction_input_identity']['roles'],physical_parameters_by_role=params,global_sensory_gains_by_role=sealed['request']['global_sensory_gain_by_role'],class_gain_specs_by_role=sealed['request']['class_gain_spec_by_role'],reference=working,candidate=candidate,original_neutral_R0=neutral,same_half_tau20_R0=tau20,comparisons=cp,
        reduction_J_percent=100*(1-candidate['J']/working['J']),all_registered_reference_R1_point_screens_passed=dual,reference_comparisons_required=['paired_working_reference','archived_original_neutral_R0','same_half_tau20_R0'],
        both_HH_components_within_bounds=bool(HH),native_device_seconds=seconds,cost_ledger=bank['cost_ledger'],authoritative_billed_wall_seconds=None,
        independent_uncertainty_available=False,SEM_from_R1_claimed=False,parent_head_R3_neutral_tie_uncertainty_resolved=False,
        next_step='Register paired R3 for a real J improvement; retain and resolve all uncertain point guards before promotion.' if candidate['J']<working['J']-1e-6 else 'Preserve the negative/ambiguous result and localize its measured response changes; no unchanged repetition or blind R3.',
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,no_new_fits=True,no_API=True,no_new_native_run=True,
        accepted=False,final_identity_locked=False)
    out.mkdir()
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),J_reference=working['J'],J_candidate=candidate['J'],reduction_percent=result['reduction_J_percent'],dual_R1_screen=dual,HH_pass=bool(HH),CPU_seconds=result['process_CPU_seconds'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
