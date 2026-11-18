"""Independent actual K3 joint R3 audit; only run after complete native bank and ingest.

Replays local raw proofs into RAM and recomputes scores/paired guards with stdlib.
Never invokes an optimizer, a native simulation or a remote operation.
"""
import argparse,collections,datetime,hashlib,importlib.util,json,math,os
from pathlib import Path
import statistics,subprocess,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
from review_actual_K3_exploratory_intrinsic_round_01 import raw,read,pin,checked,close,manual_score
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
IND=Path(__file__).resolve().parent
ROUND=OUT/'K3n3h/3class'
CONTROLLER=OUT/'K3n3h/controller.json'
ADVANCE_ROOT=ROUND/'intrinsic_advance_01'
RECEIPT=IND/'actual_K3_jointLP02_exploratory_intrinsic_R3_02_review.json'
PLAN=OUT/'K3jR3_monitor_plan_01.json'
PRIOR_R1=OUT/'K3j2/3class/intrinsic_native_review_01/verified_bank.json'
PRIOR_ADVANCE=OUT/'K3j2/3class/intrinsic_advance_01/advance.json'
PREVIOUS_REVIEWER=IND/'review_actual_K3_tauI_exploratory_intrinsic_R3_01.py'
EXPECTED_REF='hmohammadi03/t11-explore-primary-2cafae5533da'
EXPECTED_PLAN_SHA256='8fd90227cc34f8e130f282ede3d919f7408a823b5fea7f2ee0f58bfd68bdad3e'
EXPECTED_DEPLOYMENT_SHA256='1677e1ebddb2182b4e39da126119bde76327b6de03602b7b642dc3c0541d56a4'
EXPECTED_FINGERPRINT='e560000e6c2d8cc75950afccc99f8ce7d9b1fcaed1e892cd7074e3ade097a391'
COMPLETION_RECORD=None
FINALIZER_HELPER=IND/'finalize_actual_K3_jointLP02_ingest_only_recovery_02.py'
FINALIZER_HELPER_SHA256='c71103b66d3f6ecb1b25510bbb6f1942c29e1d0a95ed5c2a9786d674385a1586'
OLD=IND/'review_actual_K3_exploratory_intrinsic_round_01.py'

def complete_state():
    if COMPLETION_RECORD is not None:
        assert pin(FINALIZER_HELPER)['sha256']==FINALIZER_HELPER_SHA256,'Separate CPU finalizer source changed'
        spec=importlib.util.spec_from_file_location('_K3_joint_separate_cpu_completion',FINALIZER_HELPER)
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        completed=helper.verify_completion_record(COMPLETION_RECORD,rehash='--scalar' not in sys.argv)
        assert completed['native_review']['sha256']==pin(ROUND/'intrinsic_native_review_01/verified_bank.json')['sha256']
        return dict(ref=EXPECTED_REF,version=1,status='COMPLETE',stage='cpu_terminal_finalization_ingested',
            native_review=completed['native_review'],terminal_inventory=completed['terminal_inventory'],
            completion_record=pin(COMPLETION_RECORD),actual_advance=completed['actual_advance'],
            original_controller_stage=read(CONTROLLER)['tasks']['3class']['stage'],
            original_admission=completed['inputs']['original_admission'],CPU_recovery_provenance_note=completed.get('provenance_note'),retained_failed_CPU_runtime=completed.get('reused_collect_evidence',{}).get('failed_runtime'))
    controller=read(CONTROLLER)
    assert controller['plan']['sha256']==pin(PLAN)['sha256']==EXPECTED_PLAN_SHA256
    assert Path(controller['plan']['path']).resolve()==PLAN.resolve()
    state=controller['tasks']['3class']
    assert state.get('ref')==EXPECTED_REF and state.get('version')==1
    assert state.get('status')=='COMPLETE' and state.get('native_review') is not None
    assert state.get('stage')=='intrinsic_round_ingested','Wait for complete native bank and completed ingest; no partial review'
    assert Path(state['native_review']['path']).resolve()==(ROUND/'intrinsic_native_review_01/verified_bank.json').resolve()
    assert checked(pin(ADVANCE_ROOT/'advance.json'))['native_bank']['sha256']==state['native_review']['sha256']
    return state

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
    import csv
    complete_state()
    guards=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
    plan=read(PLAN);job=plan['jobs'][0];reference=checked(job['working_reference']);target=checked(reference['target']);prepared=checked(plan['prepared'])
    assert prepared['tasks']['3class']['target']['sha256']==reference['target']['sha256']
    assert target['images']==540 and target['observations']==10785 and target['participants']==20
    assert reference['mode']=='exploratory_verified_R3_fixed_head' and reference['head_noninferiority_qualified'] is False and reference['admitted_for_exploration_only'] is True and reference['accepted'] is False
    assert reference['DT_offset_s']==0.59814051609296 and reference['DT_slope']==1.
    assert checked(reference['old_failed_qualification'])['paired_uncertainty_review_passed'] is False
    human=target['input_pins']['dataset'];assert pin(human['path'])['sha256']==human['sha256'];G=collections.defaultdict(lambda:collections.defaultdict(list));T=collections.defaultdict(lambda:collections.defaultdict(list));people=set();trials=set();pairs=set()
    with Path(human['path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            i,label,noise=int(row['vision_sample_index']),int(row['true_label_vision']),float(row['noise_level']);p=row['subject_id'];assert row['task']=='3class' and target['image_metadata'][str(i)]==[row['source_id'],noise,label]
            assert row['trial_id'] not in trials and (p,i) not in pairs and row['valid_choice']=='True' and row['valid_DT']=='True';trials.add(row['trial_id']);pairs.add((p,i));people.add(p)
            choice=int(row['choice_vision']);DT=float(row['decision_time_s']);assert choice in range(3) and math.isfinite(DT) and DT>0;G[noise,label][p].append(choice);T[noise,label][p].append(DT)
    assert len(trials)==10785 and len(people)==20 and {i for _,i in pairs}==set(range(540))
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];assert set(G[key])==set(T[key])==people
        response=[statistics.fmean(sum(x==c for x in G[key][p])/len(G[key][p]) for p in sorted(people)) for c in range(3)]+[0.,0.]
        for x,y in zip(response,cell['choice']):close(x,y)
        close(statistics.fmean(statistics.fmean(T[key][p]) for p in sorted(people)),cell['DT']);assert sum(map(len,G[key].values()))==cell['valid_observations']['choice'] and sum(map(len,T[key].values()))==cell['valid_observations']['DT']
    advance=read(ADVANCE_ROOT/'advance.json');history=checked(advance['actual_history']);bank=read(ROUND/'intrinsic_native_review_01/verified_bank.json')
    assert advance['native_bank']['sha256']==pin(ROUND/'intrinsic_native_review_01/verified_bank.json')['sha256'] and len(bank['records'])==2
    assert history['working_head_sha256']==reference['working_head_sha256'] and history['target_sha256']==target['target_sha256'] and history['head_noninferiority_qualified'] is False and history['admitted_for_exploration_only'] is True
    original=checked(reference['original_R3_endpoints']);working=checked(reference['working_R3_endpoints']);actual_working=checked(bank['records'][0]['endpoints']);candidate=checked(bank['records'][1]['endpoints']);assert actual_working==working
    P=[r['intrinsic_parameters'] for r in bank['records']];assert P[0]==reference['current_intrinsic_parameters']
    assert P[1]['excitatory_tau_ms']==20.253896103896103 and P[1]['inhibitory_tau_ms']==10.401948051948054
    assert P[1]['w_plus']==1.6 and P[1]['inhibition_scale']==1.013047077922078
    changed=('excitatory_tau_ms','inhibitory_tau_ms','inhibition_scale')
    assert all(P[0][key]==P[1][key] for key in P[0] if key not in changed)
    envelope=checked(job['expected_request']);assert envelope['kind']=='paired_intrinsic_R3_confirmation'
    assert [r['parameters'] for r in envelope['native_request']['trials']]==P
    assert all(r['repeat_ids']==[0,1,2] and r['class_gain_spec']==reference['working_class_gain_spec'] for r in envelope['native_request']['trials'])
    assert all(r['class_gain_spec']==reference['working_class_gain_spec'] for r in bank['records'])
    assert reference['working_class_gain_spec']['class_log_gains']==[0.,.05,-.05] and reference['working_class_gain_spec']['clean_train_q95_fixed'] is True
    reference_bank=checked(reference['working_reference_bank'])
    assert checked(reference_bank['records'][0]['endpoints'])==original and reference_bank['records'][0]['class_gain_spec']['class_log_gains']==[0.,0.,0.]
    assert checked(reference_bank['records'][1]['endpoints'])==working and reference_bank['records'][1]['class_gain_spec']==reference['working_class_gain_spec']
    assert reference['native_protocol']['threshold_hz']==25. and reference['native_protocol']['stimulus_duration_ms']==500. and reference['native_protocol']['stimulus_onset_ms']==50. and reference['native_protocol']['rate_window_ms']==50.
    assert reference['native_protocol']['decision_rule']=='first_strict_threshold_crossing' and reference['geometry']['total_neurons']==3000
    assert all(r['repeat_ids']==[0,1,2] for r in bank['records'])
    physical=checked(checked(job['deployment'])['plan']);expected={(rep,item['index']):(physical['repeats'][rep]['seed'],slot) for rep in range(3) for batch in physical['repeats'][rep]['batches'] for slot,item in enumerate(batch) if item is not None}
    streams=[]
    for rows in (original,working,candidate):
        assert len(rows)==1620 and {(r['repeat'],r['index']) for r in rows}==set(expected)
        assert len({r['native_seed'] for r in rows})==3
        assert all(len({(r['native_seed'],r['slot']) for r in rows if r['index']==i})==3 for i in range(540))
        assert all([r['noise_level'],r['label']]==target['image_metadata'][str(r['index'])][1:] for r in rows)
        assert all((r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] and r['total_neurons']==3000 and r['geometry_sha256']==reference['geometry']['geometry_sha256'] and r['native_protocol_sha256']==reference['native_protocol']['protocol_sha256'] for r in rows)
        for row in rows:
            assert row['choice'] in (-1,0,1,2) and not(row['tie'] and row['timeout']) and ((row['choice']>=0)==(not(row['tie'] or row['timeout'])))
            if row['choice']>=0:assert row['L_s'] is not None and math.isfinite(row['L_s']) and row['L_s']>=0
        streams.append({(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows})
    assert streams[0]==streams[1]==streams[2]
    prior_advance=read(PRIOR_ADVANCE);prior_history=checked(job['prior_history'])
    assert prior_advance['actual_history']['sha256']==job['prior_history']['sha256']
    assert Path(prior_advance['actual_history']['path']).resolve()==Path(job['prior_history']['path']).resolve()
    oldR1=checked(prior_advance['native_bank']);assert pin(PRIOR_R1)['sha256']==prior_advance['native_bank']['sha256'] and len(oldR1['records'])==2
    for record in prior_history['records']:
        preserved=[r for r in history['records'] if r['key']==record['key']]
        assert len(preserved)==1 and preserved[0]==record,'Prior actual history record changed' 
    results=[]
    for record in bank['records']:
        rows=checked(record['endpoints']);scalar=manual_score(target,rows,reference['DT_offset_s']);matches=[r for r in history['records'] if r['parameters']==record['intrinsic_parameters'] and r['repeat_ids']==[0,1,2]];assert len(matches)==1;storedscore=checked(matches[0]['score']);compare_score(scalar,storedscore)
        assert storedscore['actual_native_objective'] is True and storedscore['complete_coverage'] is True
        prior=[r for r in oldR1['records'] if r['intrinsic_parameters']==record['intrinsic_parameters'] and r['class_gain_spec']==record['class_gain_spec']];assert len(prior)==1 and [r for r in rows if r['repeat']==0]==checked(prior[0]['endpoints'])
        for name,base in [('original_t11_theta0',original),('working_head_theta0',working)]:
            saved=matches[0]['dual_reference_comparison']['comparisons'][name];baseline=manual_score(target,base,reference['DT_offset_s']);close(saved['J_delta'],scalar['J']-baseline['J'])
            for guard in guards:close(saved['guard_deltas'][guard],scalar['metrics'][guard]-baseline['metrics'][guard])
        results.append(dict(id=record['id'],parameters=record['intrinsic_parameters'],J=scalar['J'],metrics=scalar['metrics'],actual_paths=1620,repeat_ids=[0,1,2]))
    independent={name:pair(target,candidate,base,reference['DT_offset_s'],guards) for name,base in [('original_t11_theta0',original),('working_head_theta0',working)]}
    previous_reviews=prior_advance['decision']['actual_R3_reviews'];assert len(previous_reviews)==2
    previous_by_hash={p['sha256']:checked(p) for p in previous_reviews}
    assert {p['intrinsic_parameters']['inhibition_scale'] for p in previous_by_hash.values()}=={1.,1.05}
    assert all(p['eligible_for_final_R10_review'] is False for p in previous_by_hash.values())
    reviewpins=advance['decision']['actual_R3_reviews'];reviews=[(p,checked(p)) for p in reviewpins]
    assert len(reviewpins)==len(previous_reviews)+1==3 and len({p['sha256'] for p in reviewpins})==3
    assert set(previous_by_hash)<={p['sha256'] for p in reviewpins}
    assert all(saved==previous_by_hash[p['sha256']] for p,saved in reviews if p['sha256'] in previous_by_hash)
    matches=[(p,saved) for p,saved in reviews if saved['intrinsic_parameters']==P[1]];assert len(matches)==1;storedpin,stored=matches[0]
    assert storedpin['sha256'] not in previous_by_hash and stored['working_head_sha256']==reference['working_head_sha256'] and stored['target_sha256']==target['target_sha256']
    for name,result in independent.items():
        saved=stored[name];compare_score(result['candidate'],saved['aggregate_candidate']);compare_score(result['reference'],saved['aggregate_reference']);close(result['aggregate_J_delta'],saved['aggregate_J_delta'])
        for guard,value in result['aggregate_guard_deltas'].items():close(value,saved['aggregate_guard_deltas'][guard])
        for calculated,savedstats in [(result['paired_J'],saved['paired_J'])]+[(result['paired_guards'][n],saved['paired_guards'][n]) for n in guards]:
            for key in ('mean','SD','SEM','single_repeat_variance'):close(calculated[key],savedstats[key])
            for x,y in zip(calculated['values'],savedstats['values']):close(x,y)
        assert len(saved['per_repeat'])==3
        for calculated,stored_repeat in zip(result['per_repeat'],saved['per_repeat'],strict=True):
            assert calculated['repeat']==stored_repeat['repeat'];close(calculated['J_delta'],stored_repeat['J_delta'])
            for guard,value in calculated['guard_deltas'].items():close(value,stored_repeat['guard_deltas'][guard])
            rep=calculated['repeat'];compare_score(manual_score(target,[r for r in candidate if r['repeat']==rep],reference['DT_offset_s']),stored_repeat['candidate'])
            base=original if name=='original_t11_theta0' else working
            compare_score(manual_score(target,[r for r in base if r['repeat']==rep],reference['DT_offset_s']),stored_repeat['reference'])
        design=saved['sampling_design'];assert design['complete_endpoint_coverage'] is True and design['all_images_have_distinct_actual_streams_across_repeats'] is True
        assert design['actual_paths']==design['expected_paths']==1620 and design['image_count']==540 and design['unique_physical_seed_count']==3 and design['repeat_ids']==[0,1,2]
        assert set(design['physical_seeds'])=={r['native_seed'] for r in candidate} and design['unique_seedslot_perimage_histogram']=={'3':540}
        assert design['iid_master_seed_assumption_empirically_established'] is False
        assert saved['both_HH_components_within_bounds']==(result['candidate']['metrics']['accuracy_mae']<=target['margins']['accuracy'] and result['candidate']['metrics']['DT_mean_mae_s']<=target['margins']['DT'])
        assert result['guards_passed']==saved['unchanged_five_guard_and_mean_plus_SEM_rules_passed']
    guarded=all(x['guards_passed'] for x in independent.values());finalscore=independent['working_head_theta0']['candidate'];within=finalscore['metrics']['accuracy_mae']<=target['margins']['accuracy'] and finalscore['metrics']['DT_mean_mae_s']<=target['margins']['DT'];eligible=guarded and within
    assert stored['dual_reference_R3_qualified']==guarded and stored['dual_reference_all_promotion_guards_passed']==guarded and stored['both_HH_components_within_bounds']==within and stored['eligible_for_final_R10_review']==eligible
    assert stored['accepted'] is False and stored['head_noninferiority_qualified'] is False and advance['accepted'] is False and advance['final_identity_locked'] is False
    assert stored['final_fit_accepted'] is False and stored['final_single_identity_R10_still_required'] is True
    assert advance['decision']['original_and_working_promotion_guards_required'] is True and advance['decision']['all_five_guards_required'] is True
    assert advance['decision']['accepted'] is False and advance['decision']['head_noninferiority_qualified'] is False
    oldbank=read(OUT/'K3_exploratory_R3_controller_01/3class/intrinsic_native_review_01/verified_bank.json');oldrows=[checked(r['endpoints']) for r in oldbank['records']];assert oldrows[0]==working and oldbank['records'][1]['intrinsic_parameters']['inhibition_scale']==1.05;oldinh=manual_score(target,oldrows[1],reference['DT_offset_s'])
    tau_bank=read(OUT/'K3b/3class/intrinsic_native_review_01/verified_bank.json');assert tau_bank['records'][1]['intrinsic_parameters']['inhibitory_tau_ms']==10.5
    tau_rows=checked(tau_bank['records'][1]['endpoints']);oldtau=manual_score(target,tau_rows,reference['DT_offset_s'])
    next_request=checked(advance['next_request']) if advance.get('next_request') else None
    if next_request:
        assert next_request['accepted'] is False and next_request['head_noninferiority_qualified'] is False and next_request['admitted_for_exploration_only'] is True and history['next_request']==advance['next_request']
        assert next_request['native_request']['filtered_target_sha256']==target['target_sha256'] and all(t['class_gain_spec']==reference['working_class_gain_spec'] for t in next_request['native_request']['trials'])
    return dict(human_target_rebuilt_with_stdlib_only=True,producer_score_functions_imported=False,human_rows=10785,participants=20,human_cells=15,endpoint_valid_counts=target['endpoint_valid_counts'],margins=target['margins'],fixed_offset_s=reference['DT_offset_s'],fixed_slope=1.,only_parameters_changed=list(changed),w_plus_fixed1_6=True,fixed_class_log_gains=reference['working_class_gain_spec']['class_log_gains'],old_failed_qualification_preserved=True,head_noninferiority_qualified=False,records=results,dual_reference_paired_independent=independent,dual_reference_guards_passed=guarded,both_HH_components_within_bounds=within,eligible_for_final_R10_review=eligible,stored_R3_review=storedpin,comparison_to_old_inhibition=dict(old_actual=oldinh,joint_minus_inhibition_J=finalscore['J']-oldinh['J'],joint_minus_inhibition_metrics={k:finalscore['metrics'][k]-oldinh['metrics'][k] for k in guards+('DT_mean_mae_s',)}),comparison_to_old_tauI=dict(old_actual=oldtau,joint_minus_tauI_J=finalscore['J']-oldtau['J'],joint_minus_tauI_metrics={k:finalscore['metrics'][k]-oldtau['metrics'][k] for k in guards+('DT_mean_mae_s',)}),prior_actual_R1_repeat0_exact=True,working_theta0_R3_exact=True,original_theta0_neutral_head_exact=True,actual_R3_review_count=len(reviewpins),preserved_prior_actual_R3_review_count=len(previous_reviews),prior_actual_history_unchanged=True,decision=advance['decision'],next_request=advance.get('next_request'),next_kind=next_request.get('kind') if next_request else None,sampling_note='3 distinct masterseeds; exact paired physical slots/image across original, working and candidate. Mean+SEM describes these runs under the independence assumption; distinct seeds do not empirically prove IID.',no_optimizer_invoked=True,accepted=False)

def main():
    assert not RECEIPT.exists(),'Immutable independent review already exists'
    prior_review=read(IND/'actual_K3_exploratory_intrinsic_round_01_review.json')
    assert pin(OLD)['sha256']==prior_review['reviewer']['sha256']
    assert pin(IND/'review_actual_W0_intrinsic_round_01.py')['sha256']==prior_review['pin_reader']['sha256']
    state=complete_state()
    previous_review=read(IND/'actual_K3_tauI_exploratory_intrinsic_R3_01_review.json')
    assert pin(PREVIOUS_REVIEWER)['sha256']==previous_review['reviewer']['sha256']
    joint_R1_review=read(IND/'actual_K3_jointLP02_exploratory_intrinsic_R1_01_review.json')
    assert pin(IND/'review_actual_K3_jointLP02_exploratory_intrinsic_R1_01.py')['sha256']==joint_R1_review['reviewer']['sha256']
    assert joint_R1_review['verified_bank']['sha256']==pin(PRIOR_R1)['sha256']
    assert checked(joint_R1_review['actual_advance'])==read(PRIOR_ADVANCE)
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
    assert job['deployment']['sha256']==EXPECTED_DEPLOYMENT_SHA256 and deployment['job']['kernel_slug']==EXPECTED_REF
    assert deployment['source_fingerprint']==EXPECTED_FINGERPRINT and deployment['request']==checked(job['expected_request'])['native_request']
    virtual=RECEIPT.with_name('_RAM_ONLY_K3_JOINTLP02_R3_REVIEW');assert not virtual.exists()
    print('Rehashing complete actual K3 jointLP02 R3 inventory and replaying raw proofs',flush=True)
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
    assert len(inventory_rows := checked(state['terminal_inventory'])['files'])==1248
    child_command=[sys.executable,'-B',str(Path(__file__).resolve()),'--scalar']
    if COMPLETION_RECORD is not None:child_command.extend(['--completion-record',str(Path(COMPLETION_RECORD).resolve())])
    child=subprocess.run(child_command,cwd=REPO,capture_output=True,text=True,timeout=120)
    assert child.returncode==0,child.stderr[-5000:];scientific=json.loads(child.stdout)
    inventory=checked(state['terminal_inventory'])
    review=dict(schema='independent_actual_K3_jointLP02_exploratory_intrinsic_R3_review_v2',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=pin(__file__),unchanged_previous_review_machinery=pin(OLD),adapted_from_previous_R3_reviewer=pin(PREVIOUS_REVIEWER),joint_R1_independent_review=pin(IND/'actual_K3_jointLP02_exploratory_intrinsic_R1_01_review.json'),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],verified_bank=state['native_review'],actual_advance=actual_advance,original_controller_stage=state.get('original_controller_stage',state['stage']),actual_finalization_stage=state['stage'],separate_CPU_completion_record=state.get('completion_record'),original_immutable_admission=state.get('original_admission'),CPU_recovery_provenance_note=state.get('CPU_recovery_provenance_note'),retained_failed_CPU_runtime=state.get('retained_failed_CPU_runtime'),producer_collector_reexecuted=False,short_path_ingest_recovery_used=False,inventory=dict(all_published_files_rehashed=True,file_count=len(inventory['files']),verified_bytes=sum(r['size_bytes'] for r in inventory['files']),backup_complete=True,session_status='COMPLETE'),raw_native_checks=dict(all2x540x3_endpoints_exact=True,all_validation_JSON_exact=True,cost_ledger_exact=True,strict_greater25Hz_redecoded=True,geometry3000_and_500ms_protocol_verified=True,actual_seedslot_streams_and_nominal_controls_verified=True,fresh_dualGPU_kinetic_replay_verified=True,batch_counts=dict(counts)),cost=cost,scientific=scientific,no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf8',newline='\n') as stream:json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=scientific,cost=cost),allow_nan=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion-record',type=Path)
    parser.add_argument('--scalar',action='store_true')
    args=parser.parse_args();COMPLETION_RECORD=args.completion_record
    if args.scalar:print(json.dumps(scalar_stage(),allow_nan=False))
    else:main()
