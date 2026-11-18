"""Independent actual K3 circuit R3 audit; no optimizer, remote operation or fit."""
import collections,datetime,hashlib,importlib.util,json,math,os
from pathlib import Path
import statistics,subprocess,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
from review_actual_K3_exploratory_intrinsic_round_01 import raw,read,pin,checked,close,manual_score
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
IND=Path(__file__).resolve().parent
ROUND=OUT/'K3_exploratory_R3_controller_01/3class'
ADVANCE_ROOT=OUT/'K3_R3_ad2'
RECEIPT=IND/'actual_K3_exploratory_intrinsic_R3_01_review.json'
PLAN=OUT/'K3_exploratory_R3_monitor_plan_01.json'
OLD=IND/'review_actual_K3_exploratory_intrinsic_round_01.py'

def stats(values):
    variance=statistics.variance(values)
    return dict(values=values,mean=statistics.fmean(values),SD=math.sqrt(variance),SEM=math.sqrt(variance/len(values)),single_repeat_variance=variance)

def compare_score(actual,saved):
    close(actual['J'],saved['objective']['J'])
    for name,value in actual['metrics'].items():close(value,saved['metrics'][name])

def pair(target,candidate,reference,offset,guards):
    lhs=manual_score(target,reference,offset);rhs=manual_score(target,candidate,offset)
    aggregate_J=rhs['J']-lhs['J'];aggregate_guards={name:rhs['metrics'][name]-lhs['metrics'][name] for name in guards}
    repeats=[]
    for repeat in (0,1,2):
        left=manual_score(target,[r for r in reference if r['repeat']==repeat],offset)
        right=manual_score(target,[r for r in candidate if r['repeat']==repeat],offset)
        repeats.append(dict(repeat=repeat,J_delta=right['J']-left['J'],guard_deltas={name:right['metrics'][name]-left['metrics'][name] for name in guards}))
    J=stats([r['J_delta'] for r in repeats]);G={name:stats([r['guard_deltas'][name] for r in repeats]) for name in guards}
    resolved=aggregate_J < -1e-6 and J['mean']+J['SEM'] < -1e-6 and all(aggregate_guards[name]<=1e-12 and G[name]['mean']+G[name]['SEM']<=1e-12 for name in guards)
    return dict(candidate=rhs,reference=lhs,aggregate_J_delta=aggregate_J,aggregate_guard_deltas=aggregate_guards,paired_J=J,paired_guards=G,per_repeat=repeats,guards_passed=resolved)

def scalar_stage():
    sys.path.insert(0,str(REPO))
    from tools import exploratory_intrinsic_wang as a
    from behavioral.research.filtered_wang_target import prepare_target,score_native
    from behavioral.research import native_sampling_design
    plan=read(PLAN);job=plan['jobs'][0]
    rp,reference,target,registry=a._read_lock(job['working_reference']['path'])
    advance=read(ADVANCE_ROOT/'advance.json')
    hp,history,_=a._history(advance['actual_history']['path'],rp,reference,target,registry)
    prepared=checked(plan['prepared'])
    assert prepare_target(prepared['selected_data']['path'],'3class')==target
    assert target['images']==540 and target['observations']==10785 and target['participants']==20
    assert reference['head_noninferiority_qualified'] is False and reference['admitted_for_exploration_only'] is True and reference['accepted'] is False
    assert reference['DT_offset_s']==0.59814051609296 and reference['DT_slope']==1.
    assert checked(reference['old_failed_qualification'])['paired_uncertainty_review_passed'] is False
    bank=read(ROUND/'intrinsic_native_review_01/verified_bank.json')
    assert len(bank['records'])==2
    original=checked(reference['original_R3_endpoints']);working=checked(reference['working_R3_endpoints'])
    actual_working=checked(bank['records'][0]['endpoints']);candidate=checked(bank['records'][1]['endpoints'])
    assert actual_working==working
    arrays=[original,working,candidate]
    expected={(rep,i) for rep in (0,1,2) for i in range(540)}
    streams=[]
    for rows in arrays:
        assert len(rows)==1620 and {(r['repeat'],r['index']) for r in rows}==expected
        streams.append({(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows})
    assert streams[0]==streams[1]==streams[2]
    results=[]
    for record in bank['records']:
        rows=checked(record['endpoints']);score=score_native(target,rows,reference['DT_offset_s'],reference_rows=working)
        scalar=manual_score(target,rows,reference['DT_offset_s']);compare_score(scalar,score)
        matches=[r for r in history['records'] if r['parameters']==record['intrinsic_parameters'] and r['repeat_ids']==[0,1,2]]
        assert len(matches)==1 and checked(matches[0]['score'])==score
        for name,base in [('original_t11_theta0',original),('working_head_theta0',working)]:
            saved=matches[0]['dual_reference_comparison']['comparisons'][name]
            baseline=manual_score(target,base,reference['DT_offset_s'])
            close(saved['J_delta'],scalar['J']-baseline['J'])
            for guard in a.GUARDS:close(saved['guard_deltas'][guard],scalar['metrics'][guard]-baseline['metrics'][guard])
        results.append(dict(id=record['id'],parameters=record['intrinsic_parameters'],J=scalar['J'],metrics=scalar['metrics'],actual_paths=1620,repeat_ids=[0,1,2]))
    independent={name:pair(target,candidate,base,reference['DT_offset_s'],a.GUARDS) for name,base in [('original_t11_theta0',original),('working_head_theta0',working)]}
    reviewpins=advance['decision']['actual_R3_reviews'];assert len(reviewpins)==1
    stored=checked(reviewpins[0])
    for name,result in independent.items():
        saved=stored[name]
        compare_score(result['candidate'],saved['aggregate_candidate']);compare_score(result['reference'],saved['aggregate_reference'])
        close(result['aggregate_J_delta'],saved['aggregate_J_delta'])
        for guard,value in result['aggregate_guard_deltas'].items():close(value,saved['aggregate_guard_deltas'][guard])
        for calculated,savedstats in [(result['paired_J'],saved['paired_J'])]+[(result['paired_guards'][n],saved['paired_guards'][n]) for n in a.GUARDS]:
            for key in ('mean','SD','SEM','single_repeat_variance'):close(calculated[key],savedstats[key])
            assert calculated['values']==savedstats['values']
        assert result['guards_passed']==saved['unchanged_five_guard_and_mean_plus_SEM_rules_passed']
    guarded=all(x['guards_passed'] for x in independent.values())
    finalscore=independent['working_head_theta0']['candidate']
    within=finalscore['metrics']['accuracy_mae']<=target['margins']['accuracy'] and finalscore['metrics']['DT_mean_mae_s']<=target['margins']['DT']
    eligible=guarded and within
    assert stored['dual_reference_all_promotion_guards_passed']==guarded and stored['both_HH_components_within_bounds']==within and stored['eligible_for_final_R10_review']==eligible
    assert stored['accepted'] is False and stored['head_noninferiority_qualified'] is False
    assert advance['accepted'] is False and advance['final_identity_locked'] is False
    if eligible:
        assert advance['decision']['status']=='actual_intrinsic_R3_within_HH_requires_independent_final_R10_confirmation'
        assert advance['decision']['nominated_parameters']==bank['records'][1]['intrinsic_parameters'] and advance['next_request'] is None
    else:assert advance['decision']['status']!='actual_intrinsic_R3_within_HH_requires_independent_final_R10_confirmation'
    next_request=checked(advance['next_request']) if advance.get('next_request') else None
    if next_request:
        assert next_request['accepted'] is False and next_request['head_noninferiority_qualified'] is False
        a._native_ancestry(rp,reference,next_request['native_request'])
    return dict(human_target_rebuilt_from_selected_CSV=True,human_rows=target['observations'],participants=20,human_cells=15,endpoint_valid_counts=target['endpoint_valid_counts'],margins=target['margins'],fixed_offset_s=reference['DT_offset_s'],fixed_slope=1.,old_failed_qualification_preserved=True,head_noninferiority_qualified=False,records=results,dual_reference_paired_independent=independent,dual_reference_guards_passed=guarded,both_HH_components_within_bounds=within,eligible_for_final_R10_review=eligible,stored_R3_review=reviewpins[0],decision=advance['decision'],next_request=advance.get('next_request'),next_kind=next_request.get('kind') if next_request else None,sampling_design=native_sampling_design.describe(candidate,expected_image_ids=target['image_ids'],expected_repeat_ids=[0,1,2]),no_optimizer_invoked=True,accepted=False)

def main():
    assert not RECEIPT.exists(),'Immutable independent review already exists'
    prior_review=read(IND/'actual_K3_exploratory_intrinsic_round_01_review.json')
    assert pin(OLD)['sha256']==prior_review['reviewer']['sha256']
    assert pin(IND/'review_actual_W0_intrinsic_round_01.py')['sha256']==prior_review['pin_reader']['sha256']
    state=read(OUT/'K3_exploratory_R3_controller_01/controller.json')['tasks']['3class']
    assert state['status']=='COMPLETE' and state['native_review'] is not None
    assert state['stage'] in ('intrinsic_round_ingested','local_stage_failure_preserved_requires_review')
    actual_advance=pin(ADVANCE_ROOT/'advance.json')
    assert checked(actual_advance)['native_bank']['sha256']==state['native_review']['sha256']
    path=REPO/'tools/exploratory_filtered_wang_gpu.py'
    assert pin(path)['sha256']=='f0259ef1fa32938b48b77e42b6b39e83982055a2345e17bb993f559cb16c848d'
    spec=importlib.util.spec_from_file_location('_independent_K3_R3',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original,source=module.collector_function();memory={}
    def ram_save(path,value):
        value=json.loads(json.dumps(value,allow_nan=False));data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();memory[str(Path(path).resolve())]=value
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest())
    marker='    from tools.propose_final_wang_fit import save'
    assert source.count(marker)==1 and source.count('    output.mkdir(parents=True)')==1
    source=source.replace(marker,marker+'\n    save = _ram_save').replace('    output.mkdir(parents=True)','    # Independent RAM-only output sink.')
    namespace=dict(original.__globals__,_ram_save=ram_save);exec(compile(source,str(path)+':RAM_review','exec'),namespace)
    job=read(PLAN)['jobs'][0];deployment=checked(job['deployment'])
    assert deployment['job']['kernel_slug']=='hmohammadi03/t11-explore-primary-c734ae8b6516'
    virtual=RECEIPT.with_name('_RAM_ONLY_K3_CIRCUIT_R3_REVIEW');assert not virtual.exists()
    print('Rehashing complete K3 circuit R3 inventory and replaying raw proofs',flush=True)
    bank=namespace['collect'](BASE,Path(job['deployment']['path']),Path(state['terminal_inventory']['path']),virtual)
    saved=checked(state['native_review']);assert len(bank['records'])==len(saved['records'])==2
    for new,prior in zip(bank['records'],saved['records'],strict=True):
        assert memory[new['endpoints']['path']]==checked(prior['endpoints'])
        assert memory[new['native_validation']['path']]==checked(prior['native_validation'])
        for key in prior.keys()-{'endpoints','native_validation'}:assert new[key]==prior[key],key
    assert memory[bank['cost_ledger']['path']]==checked(saved['cost_ledger'])
    assert bank['source_identity']==saved['source_identity'] and bank['inventory']==saved['inventory']
    from tools import review_wang_accuracy_dt_native as audit
    uploaded=audit.verified_uploaded_overlay(deployment);cache=json.loads(uploaded['import_native_cache.json'])
    archive,_=audit.complete_inventory(state['terminal_inventory']['path'],Path(job['deployment']['path']).parent,dict(ref=deployment['job']['kernel_slug'],version=1,owner='hmohammadi03',job=deployment['job']['job']))
    cached={'wang_fit/'+f['name'] for parent in cache['parents'] for f in parent['files']};counts=collections.Counter();costs=collections.Counter()
    proofs=[n for n in archive.verified if n.startswith('wang_fit/native/trials/') and n.endswith('/verified.json')]
    for name in proofs:
        status='cached' if name in cached else 'fresh';counts[status+('_data' if '/batch-' in name else '_control')]+=1
        proof=read(archive.verified[name]);costs[status]+=proof['native_end']-proof['native_start']
    assert dict(counts)==dict(cached_data=108,cached_control=8,fresh_data=54,fresh_control=4),counts
    cost=checked(saved['cost_ledger']);assert math.isclose(costs['fresh'],cost['native_device_seconds'],rel_tol=0,abs_tol=1e-9);assert math.isclose(costs['cached'],cost['reused_native_device_seconds'],rel_tol=0,abs_tol=1e-9)
    attestation=read(Path(job['deployment']['path']).with_name('official_start_attestation.json'))
    assert attestation['ref']==deployment['job']['kernel_slug'] and attestation['version_number']==deployment['submission']['version_number']==1
    assert attestation['is_private'] is True and attestation['machine_shape']=='NvidiaTeslaT4'
    assert attestation['source_fingerprint']==deployment['source_fingerprint']==deployment['submission']['source_fingerprint']
    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--scalar'],cwd=REPO,capture_output=True,text=True,timeout=120)
    assert child.returncode==0,child.stderr[-5000:];scientific=json.loads(child.stdout)
    inventory=checked(state['terminal_inventory'])
    review=dict(schema='independent_actual_K3_exploratory_intrinsic_R3_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=pin(__file__),unchanged_previous_review_machinery=pin(OLD),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],verified_bank=state['native_review'],actual_advance=actual_advance,original_controller_stage=state['stage'],short_path_ingest_recovery_used=True,inventory=dict(all_published_files_rehashed=True,file_count=len(inventory['files']),verified_bytes=sum(r['size_bytes'] for r in inventory['files']),backup_complete=True,session_status='COMPLETE'),raw_native_checks=dict(all2x540x3_endpoints_exact=True,all_validation_JSON_exact=True,cost_ledger_exact=True,strict_greater25Hz_redecoded=True,geometry3000_and_500ms_protocol_verified=True,actual_seedslot_streams_and_nominal_controls_verified=True,fresh_dualGPU_kinetic_replay_verified=True,batch_counts=dict(counts)),cost=cost,scientific=scientific,no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf8',newline='\n') as stream:json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=scientific,cost=cost),allow_nan=False))

if __name__=='__main__':
    if '--scalar' in sys.argv:print(json.dumps(scalar_stage(),allow_nan=False))
    else:main()