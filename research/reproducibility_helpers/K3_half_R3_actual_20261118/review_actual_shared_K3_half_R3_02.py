"""Independent fixed-half K3 R3 review, gated on preserved terminal completion.

No collector invocation, new bank, optimizer, simulation or API. The approved
raw audit is replayed per role in memory; human means, scores and paired
qualification are separately implemented below with standard-library arithmetic.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, importlib.util, json, math, os
from pathlib import Path
import statistics, sys, time
from datetime import datetime, timezone

sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
APPROVED=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
IND=Path(__file__).resolve().parent
FINAL=OUT/'K3_half_R3_finalizer_01'
PLAN=OUT/'K3_half_R3_finalization_plan_01.json'
DEP=WORK/'work/k3_half_R3_01/arminarabi/t11-half-r3-d94875f42809/deployment.json'
REF='arminarabi/t11-half-r3-d94875f42809'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
OFFSET=.59814051609296
FROZEN_PLAN_SHA='dc83516adf387fa1c19c65c769f9be82ad03b8d1c45c1a60c57e1df473ef8add'
PRE_SUBMISSION_SHA='855f476c98f2084378c5159cd57cfd9a8d54dea440feeb9c32116040bfef0d0e'
PREPARATION_PROOF_SHA='357f8efbf27a1241cd403fb0a212f7f18199d147fe1d95315561536e51bf4dc8'
PINNED={
    str(PLAN):'a114a032bef99357c5fae83b20e43f2e00d446ad07fc73392d9b48d228cf6606',
    str(DEP.with_name('paired_plan.json')):FROZEN_PLAN_SHA,
    str(DEP.with_name('prepared_deployment_before_submission_01.json')):PRE_SUBMISSION_SHA,
    str(DEP.with_name('R3_preparation_proof.json')):PREPARATION_PROOF_SHA,
    str(DEP):'68cf923eb825b8fad5e64a5885ce9f7a70064e2a2ff089f1cb03a4e47a1d4ebc',
    str(REPO/'tools/collect_shared_K3_half_R3.py'):'ac428b274500fc60021ff95aa2013bd0c0cedc557829f4b3f830051d54f63e5e',
    str(REPO/'tools/collect_shared_rank_one_wang.py'):'e8344fe63b55cea55d8ccfba938aa08f18299260a4c95b5fc530b5589fc12404',
    str(REPO/'tools/review_shared_rank_one_wang_native.py'):'f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c',
    str(IND/'review_actual_shared_K3_half_rank_one_R1_02.py'):'c14a7083d76efbd14d49206d83e27e8d893c538d04dc37cb98aab9142a53d867',
}


def raw(path):
    path=Path(path)
    if os.name=='nt' and not str(path).startswith('\\\\?\\'):
        path=Path('\\\\?\\'+str(path.resolve()))
    return path.read_bytes()


def read(path):return json.loads(raw(path))


def pin(path):
    value=raw(path)
    return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(value).hexdigest(),bytes=len(value))


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],('Changed pin',receipt['path'])
    return read(receipt['path'])


def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def stats(values):
    assert len(values)==3 and all(math.isfinite(x) for x in values)
    variance=statistics.variance(values)
    return dict(values=list(values),mean=statistics.fmean(values),SD=math.sqrt(variance),
        SEM=math.sqrt(variance/3),single_repeat_variance=variance)


def manual_score(target,rows,offset):
    groups=collections.defaultdict(list)
    for row in rows:groups[row['noise_level'],row['label']].append(row)
    acc,dt,jsd,bias=[],[],[],[0.]*3
    assert rows and len(target['cells'])==15
    for cell in target['cells']:
        part=groups[cell['noise_level'],cell['label']];assert part
        response=[sum((r['choice'] if r['choice']>=0 else 3+int(r['timeout']))==c for r in part)/len(part) for c in range(5)]
        unique=[r for r in part if r['choice']>=0]
        assert unique and all(math.isfinite(r['L_s']) and r['L_s']+offset>0 for r in unique)
        acc.append(abs(response[cell['label']]-cell['choice'][cell['label']]))
        dt.append(abs(statistics.fmean(r['L_s']+offset for r in unique)-cell['DT']))
        middle=[(a+b)/2 for a,b in zip(response,cell['choice'],strict=True)]
        jsd.append(.5*math.fsum(p*math.log2(p/m) for distribution in (response,cell['choice'])
            for p,m in zip(distribution,middle,strict=True) if p))
        for c in range(3):bias[c]+=(response[c]-cell['choice'][c])/15
    metrics=dict(accuracy_mae=statistics.fmean(acc),DT_mean_mae_s=statistics.fmean(dt),
        choice_jsd=statistics.fmean(jsd),max_response_bias=max(map(abs,bias)),
        tie_fraction=sum(r['tie'] for r in rows)/len(rows),timeout_fraction=sum(r['timeout'] for r in rows)/len(rows))
    return dict(J=max(metrics['accuracy_mae']/target['margins']['accuracy'],
        metrics['DT_mean_mae_s']/target['margins']['DT']),metrics=metrics)


def compare_score(actual,stored):
    close(actual['J'],stored['objective']['J'])
    assert stored['actual_native_objective'] is True and stored['complete_coverage'] is True
    for name,value in actual['metrics'].items():close(value,stored['metrics'][name])


def human_rebuild(target):
    assert target['task']=='3class' and target['images']==540 and target['observations']==10785 and target['participants']==20
    human=target['input_pins']['dataset'];assert pin(human['path'])['sha256']==human['sha256']
    G=collections.defaultdict(lambda:collections.defaultdict(list));T=collections.defaultdict(lambda:collections.defaultdict(list))
    people,trials,pairs=set(),set(),set()
    with Path(human['path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            i,label,noise=int(row['vision_sample_index']),int(row['true_label_vision']),float(row['noise_level']);p=row['subject_id']
            assert row['task']=='3class' and target['image_metadata'][str(i)]==[row['source_id'],noise,label]
            assert row['trial_id'] not in trials and (p,i) not in pairs and row['valid_choice']=='True' and row['valid_DT']=='True'
            trials.add(row['trial_id']);pairs.add((p,i));people.add(p)
            choice=int(row['choice_vision']);DT=float(row['decision_time_s'])
            assert choice in range(3) and math.isfinite(DT) and DT>0
            G[noise,label][p].append(choice);T[noise,label][p].append(DT)
    assert len(trials)==10785 and len(people)==20 and {i for _,i in pairs}==set(range(540))
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];assert set(G[key])==set(T[key])==people
        response=[statistics.fmean(sum(x==c for x in G[key][p])/len(G[key][p]) for p in sorted(people)) for c in range(3)]+[0.,0.]
        for a,b in zip(response,cell['choice'],strict=True):close(a,b)
        close(statistics.fmean(statistics.fmean(T[key][p]) for p in sorted(people)),cell['DT'])
        assert sum(map(len,G[key].values()))==cell['valid_observations']['choice']
        assert sum(map(len,T[key].values()))==cell['valid_observations']['DT']
    assert target['margins']['accuracy']==.08143798657944765 and target['margins']['DT']==.156621185006139
    return dict(rows=10785,people=20,images=540,cells=15,dataset=human,
        weighting='equal participant weights within each condition; equal class x noise conditions')


def plan_master_seeds(plan):
    selected=plan['repeats'][:3]
    assert [r['repeat'] for r in selected]==[0,1,2]
    seeds=[r['seed'] for r in selected]
    assert all(type(seed) is int and 0<seed<2**32 for seed in seeds)
    assert len(seeds)==len(set(seeds))==3,'Three distinct registered master seeds remain mandatory'
    assert seeds[0]==2026110201,'Repeat0 must retain the original actual R1 master seed'
    return seeds


def authenticate_plan(ctx,bank):
    # Authenticate independently preserved pre-submission bytes, not observed
    # endpoint values or a retrospective list of seeds.
    doc=ctx['sealed'];snapshot=DEP.with_name('prepared_deployment_before_submission_01.json')
    assert pin(snapshot)['sha256']==PRE_SUBMISSION_SHA
    before=read(snapshot);assert before['status']=='prepared_local' and 'submission' not in before
    for key in ('job','plan','request','package_sha256','source_fingerprint','notebook','dataset','original_payload'):
        assert before[key]==doc[key],('Pre-submission scientific/source identity changed',key)
    receipt=doc['plan'];assert receipt==before['plan'] and receipt['sha256']==FROZEN_PLAN_SHA
    plan=checked(receipt);manifest=checked(bank['input_manifest'])
    manifest_plan=manifest['pins']['paired_plan']
    assert manifest_plan['sha256']==FROZEN_PLAN_SHA and checked(manifest_plan)==plan
    assert ctx['inputs']['plan']==plan and ctx['request']['paired_plan_sha256']==FROZEN_PLAN_SHA
    assert manifest['identity']['paired_plan']==FROZEN_PLAN_SHA
    proofpath=DEP.with_name('R3_preparation_proof.json');assert pin(proofpath)['sha256']==PREPARATION_PROOF_SHA
    proof=read(proofpath);seeds=plan_master_seeds(plan)
    assert proof['deployment']['sha256']==PRE_SUBMISSION_SHA and proof['master_seeds']==seeds
    assert proof['repeat_ids']==[0,1,2]
    expected_manifest=proof['frozen_head_input_manifest'];actual_manifest=bank['input_manifest']
    assert expected_manifest['sha256']==actual_manifest['sha256']
    assert Path(expected_manifest['path']).resolve()==Path(actual_manifest['path']).resolve()
    assert pin(expected_manifest['path'])['sha256']==expected_manifest['sha256']
    assert proof['new_fits']==proof['remote_submissions']==0
    provenance=dict(paired_plan=receipt,frozen_input_manifest_plan=manifest_plan,
        pre_submission_snapshot=pin(snapshot),preparation_proof=pin(proofpath),
        registered_master_seeds=seeds,source='Exact frozen pre-submission plan; never inferred from native outputs',
        schedule_was_fixed_before_submission=True,original_repeat0_seed_preserved=True)
    return plan,provenance


def validate_rows(rows,target,identity,plan):
    expected={(rep,item['index']):(plan['repeats'][rep]['seed'],slot) for rep in (0,1,2)
        for batch in plan['repeats'][rep]['batches']
        for slot,item in enumerate(batch['items'] if isinstance(batch,dict) else batch) if item is not None}
    assert len(rows)==len(expected)==1620 and len({(r['repeat'],r['index']) for r in rows})==1620
    assert {(r['repeat'],r['index']) for r in rows}==set(expected)
    assert {r['native_seed'] for r in rows}==set(plan_master_seeds(plan))
    for row in rows:
        assert (row['native_seed'],row['slot'])==expected[row['repeat'],row['index']]
        assert row['total_neurons']==3000 and row['geometry_sha256']==identity['geometry']['geometry_sha256']
        assert row['native_protocol_sha256']==identity['native_protocol']['protocol_sha256']
        assert target['image_metadata'][str(row['index'])]==[row['source_id'],row['noise_level'],row['label']]
        assert row['choice'] in (-1,0,1,2) and type(row['tie']) is bool and type(row['timeout']) is bool
        assert not(row['tie'] and row['timeout']) and ((row['choice']>=0)==(not(row['tie'] or row['timeout'])))
        if row['choice']>=0:assert math.isfinite(row['L_s']) and row['L_s']>=0
    assert all(len({(r['native_seed'],r['slot']) for r in rows if r['index']==i})==3 for i in range(540))
    return {(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows}


def pair(target,candidate,reference):
    scores=[manual_score(target,part,OFFSET) for part in (candidate,reference)]
    aggregate_J=scores[0]['J']-scores[1]['J']
    aggregate_guards={g:scores[0]['metrics'][g]-scores[1]['metrics'][g] for g in GUARDS}
    repeats=[]
    for rep in (0,1,2):
        lhs=manual_score(target,[r for r in candidate if r['repeat']==rep],OFFSET)
        rhs=manual_score(target,[r for r in reference if r['repeat']==rep],OFFSET)
        repeats.append(dict(repeat=rep,candidate=lhs,reference=rhs,J_delta=lhs['J']-rhs['J'],
            guard_deltas={g:lhs['metrics'][g]-rhs['metrics'][g] for g in GUARDS}))
    J=stats([r['J_delta'] for r in repeats]);G={g:stats([r['guard_deltas'][g] for r in repeats]) for g in GUARDS}
    guards=all(aggregate_guards[g]<=1e-12 and G[g]['mean']<=1e-12 for g in GUARDS)
    improvement=aggregate_J < -1e-6 and J['mean'] < -1e-6
    resolved=J['mean']+J['SEM'] < -1e-6 and all(G[g]['mean']+G[g]['SEM']<=1e-12 for g in GUARDS)
    return dict(aggregate_candidate=scores[0],aggregate_reference=scores[1],aggregate_J_delta=aggregate_J,
        aggregate_guard_deltas=aggregate_guards,paired_J=J,paired_guards=G,per_repeat=repeats,
        all_five_guards_qualified=guards,aggregate_and_paired_J_improve=improvement,
        descriptive_mean_plus_one_SEM_screen_resolved=resolved,paired_uncertainty_review_passed=guards and improvement and resolved,
        bridge_stage_qualified=guards and improvement and resolved)


def compare_pair(actual,stored,plan):
    for key in ('aggregate_candidate','aggregate_reference'):compare_score(actual[key],stored[key])
    close(actual['aggregate_J_delta'],stored['aggregate_J_delta'])
    for g in GUARDS:close(actual['aggregate_guard_deltas'][g],stored['aggregate_guard_deltas'][g])
    for a,b in [(actual['paired_J'],stored['paired_J'])]+[(actual['paired_guards'][g],stored['paired_guards'][g]) for g in GUARDS]:
        for key in ('mean','SD','SEM','single_repeat_variance'):close(a[key],b[key])
        for x,y in zip(a['values'],b['values'],strict=True):close(x,y)
    for a,b in zip(actual['per_repeat'],stored['per_repeat'],strict=True):
        assert a['repeat']==b['repeat'];close(a['J_delta'],b['J_delta'])
        compare_score(a['candidate'],b['candidate']);compare_score(a['reference'],b['reference'])
        for g in GUARDS:close(a['guard_deltas'][g],b['guard_deltas'][g])
    for key in ('all_five_guards_qualified','aggregate_and_paired_J_improve',
                'descriptive_mean_plus_one_SEM_screen_resolved','paired_uncertainty_review_passed','bridge_stage_qualified'):
        assert actual[key]==stored[key],key
    design=stored['sampling_design']
    assert design['actual_paths']==design['expected_paths']==1620 and design['image_count']==540
    assert design['repeat_ids']==[0,1,2] and design['unique_physical_seed_count']==3
    assert set(design['physical_seeds'])==set(plan_master_seeds(plan))
    assert design['complete_endpoint_coverage'] is True and design['all_images_have_distinct_actual_streams_across_repeats'] is True
    assert design['unique_seedslot_perimage_histogram']=={'3':540} and design['iid_master_seed_assumption_empirically_established'] is False
    assert stored['final_fit_accepted'] is False and stored['final_R10_still_required'] is True


def terminal_inputs(completion_path):
    # Fail before creating an output or taking a numerical lock if not terminal.
    assert Path(completion_path).is_file(),'Wait for the existing finalizer; never create another collector'
    assert Path(completion_path).resolve()==(FINAL/'completion_record.json').resolve(),'Only this registered exact finalizer completion is eligible'
    for path,value in PINNED.items():assert pin(path)['sha256']==value,('Pinned source/input changed',path)
    completion=read(completion_path);reg=checked(completion['registration']);state=read(FINAL/'runtime.json')
    assert reg==read(PLAN) and completion['status']==state['status']=='paired_R3_bank_verified_pending_independent_review'
    assert completion['schema']=='exact_shared_K3_R3_terminal_completion_v1' and completion['accepted'] is False
    assert completion['deployment']==reg['deployment'] and completion['deployment']['sha256']==pin(DEP)['sha256']
    assert completion['automatic_next_submission'] is False and state['automatic_next_submission'] is False
    for receipt in reg['bindings']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    observer=read(reg['observer']);inventory=checked(observer['terminal_inventory'])
    assert observer['ref']==REF and observer['version']==1 and observer['task_status']=='COMPLETE'
    assert observer['status']=='terminal_backup_ready_for_independent_review'
    assert inventory['ref']==REF and inventory['version_number']==1 and inventory['session_status']=='COMPLETE'
    assert inventory['backup_complete'] is True and inventory['listing_stale'] is False and inventory['status']=='backed_up'
    assert not inventory['errors'] and inventory['available_files']==inventory['downloaded_files']==len(inventory['files'])
    assert pin(FINAL/'terminal_inventory.json')['sha256']==observer['terminal_inventory']['sha256']
    assert len(completion['stages'])==1 and completion['stages'][0]['stage']=='collect'
    return completion,reg,inventory


def review(completion,reg,inventory,life):
    start,cpu=time.monotonic(),time.process_time()
    life.verify_stage_process(completion['stages'][0])
    bank=checked(completion['native_bank']);qualification=checked(completion['qualification'])
    assert bank['schema']=='shared_K3_connector_verified_native_R3_bank_v1' and bank['status']=='independently_verified_native_bank'
    assert bank['accepted'] is False and bank['final_identity_locked'] is False
    for key in ('source','core_source','local_preparation','official_attestation','input_manifest','study','prepared_run','target'):
        assert pin(bank[key]['path'])['sha256']==bank[key]['sha256'],key
    assert bank['source']['sha256']==pin(REPO/'tools/collect_shared_K3_half_R3.py')['sha256']
    assert bank['core_source']['sha256']==pin(REPO/'tools/review_shared_rank_one_wang_native.py')['sha256']
    assert bank['actual_R1_only_no_paired_uncertainty'] is False and bank['R10_and_final_controls_still_required'] is True
    assert bank['deployment']==reg['deployment'] and bank['inventory']['sha256']==pin(FINAL/'terminal_inventory.json')['sha256']
    assert qualification['verified_native_bank']==completion['native_bank'] and qualification['amplitude']==.5
    assert qualification['repeat_ids']==[0,1,2] and qualification['independent_review_still_required'] is True
    assert qualification['source']==pin(REPO/'tools/collect_shared_K3_half_R3.py')
    assert completion['cost_ledger']==bank['cost_ledger']
    assert qualification['accepted'] is False and qualification['final_identity_locked'] is False and qualification['final_R10_still_required'] is True
    # Construct the existing strict per-role auditors only. Do NOT invoke collect.
    sys.path.insert(0,str(REPO))
    wrapper=load(REPO/'tools/collect_shared_K3_half_R3.py','_independent_half_R3_raw')
    half=wrapper.support(Path(reg['half_support']['path']))
    namespace,sources,raw_source=wrapper.collector(half)
    assert hashlib.sha256(raw_source.encode()).hexdigest()==qualification['generated_raw_core_sha256']
    assert {n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()}==qualification['generated_collector_functions_sha256']
    ctx=namespace['intake'](APPROVED,DEP);archive,ip=ctx['audit'].complete_inventory(FINAL/'terminal_inventory.json',DEP.parent,ctx['remote'])
    assert ip['sha256']==bank['inventory']['sha256']
    published,gate,identity=namespace['verify_stage'](archive,ctx)
    assert identity==bank['source_identity'] and ctx['attestation']==bank['official_attestation']
    target,clock,refs,old_costs=namespace['references'](ctx)
    assert target==checked(bank['target']) and clock['DT_slope']==1. and clock['DT_offset_s']==OFFSET
    human=human_rebuild(target);plan,plan_provenance=authenticate_plan(ctx,bank);iid=ctx['inputs']['identity']
    assert iid['DT_slope']==1. and iid['DT_offset_s']==OFFSET and iid['geometry']['total_neurons']==3000
    assert iid['native_protocol']['threshold_hz']==25. and iid['native_protocol']['stimulus_duration_ms']==500.
    assert iid==checked(bank['input_manifest'])['identity'] and bank['input_manifest']==ctx['preparation']['candidate_input']
    assert {r['role'] for r in bank['records']}=={'reference','candidate'} and len(bank['records'])==2
    by_role={r['role']:r for r in bank['records']};rows={};seconds=[];proof_names=[];records=[]
    for role in ('reference','candidate'):
        decoded=namespace['decode_role'](ctx,archive,role);record=by_role[role]
        rows[role]=checked(record['endpoints']);assert decoded['rows']==rows[role]
        assert len(decoded['proof_names'])==87 and len(rows[role])==1620
        assert record['repeat_ids']==[0,1,2] and record['physical_trial_identity']==decoded['physical_trial_identity']
        assert record['intrinsic_parameters']==iid['intrinsic_parameters'] and record['class_gain_spec']==iid['class_gain_spec']
        assert record['input_identity_sha256']==ctx['request']['input_identity_sha256']
        validate_rows(rows[role],target,iid,plan)
        with namespace['core'].arm_identities(ctx['audit'],namespace['support'],namespace['native'],ctx['request'],role):
            ctx['audit'].verify_producer_summary(published,25.,decoded['arm'],decoded['physical_trial_identity'],role,
                iid['intrinsic_parameters'],decoded['protocol'],(0,1,2),'all',list(range(540)),iid['geometry'],plan)
        for name in decoded['proof_names']:
            proof=read(archive.verified[name]);a,b=proof['native_start'],proof['native_end']
            assert math.isfinite(a) and math.isfinite(b) and 0<=a<=b
            seconds.append(b-a);proof_names.append(name)
        score=manual_score(target,rows[role],OFFSET);compare_score(score,checked(record['score']))
        validation=checked(record['native_validation'])
        for field in ('complete_81_DATA_plus_six_nominal_controls','kinetic_and_dual_GPU_replay_verified',
            'original_technical_replay_verified','strict25_and_runtime_and_seedslots_verified',
            'fresh_working_R3_replay_verified','actual_native_execution'):
            assert validation[field] is True,field
        assert validation['accepted'] is False and validation['synthetic'] is False and validation['fantasy'] is False
        within=score['metrics']['accuracy_mae']<=target['margins']['accuracy'] and score['metrics']['DT_mean_mae_s']<=target['margins']['DT']
        assert within==record['both_HH_components_within_bounds']
        records.append(dict(role=role,actual_paths=1620,repeat_ids=[0,1,2],**score,both_HH_components_within_bounds=within))
    assert rows['reference']==refs['working']['rows']
    neutral=refs['original_neutral']['rows'];validate_rows(neutral,target,iid,plan)
    assert {k:{n:v for n,v in value.items() if n!='rows'} for k,value in refs.items()}==bank['archived_reference_provenance']
    assert rows['reference']==checked(bank['archived_reference_provenance']['working']['endpoints'])
    assert neutral==checked(bank['archived_reference_provenance']['original_neutral']['endpoints'])
    compare_score(manual_score(target,neutral,OFFSET),checked(bank['archived_original_neutral_R3_score']))
    # A fresh R0 reproduction belongs to R3, never a fourth observation.
    prior=read(OUT/'shared_K3_rank_one_half_finalizer_01/verified_01/verified_bank.json')
    assert pin(OUT/'shared_K3_rank_one_half_finalizer_01/verified_01/verified_bank.json')['sha256']=='38c5ea735c6cd2b8fec4848046c8f7f2e5c14c3d7742c547ffa269a97c52ec43'
    for role in ('reference','candidate'):
        old=next(r for r in prior['records'] if r['role']==role)
        assert [r for r in rows[role] if r['repeat']==0]==checked(old['endpoints'])
    comparisons={name:pair(target,rows['candidate'],base) for name,base in
        [('paired_working_reference',rows['reference']),('original_neutral_reference',neutral)]}
    for name,value in comparisons.items():compare_pair(value,qualification['reviews'][name],plan)
    for role in ('reference','candidate'):
        score=manual_score(target,rows[role],OFFSET)
        for name,base in [('paired_working_reference',rows['reference']),('archived_original_neutral_R3',neutral)]:
            baseline=manual_score(target,base,OFFSET);saved=by_role[role]['comparisons'][name]
            close(saved['J_delta'],score['J']-baseline['J'])
            for g in GUARDS:close(saved['guard_deltas'][g],score['metrics'][g]-baseline['metrics'][g])
    counts=collections.Counter('DATA' if '/batch-' in n else 'control' for n in proof_names)
    assert len(set(proof_names))==174 and counts==dict(DATA=162,control=12)
    # The complete-inventory audit rehashed all members; independently total size.
    total=0
    for item in inventory['files']:
        actual=pin(item['local_path']);assert actual['sha256']==item['sha256'] and actual['bytes']==item['size_bytes']
        total+=actual['bytes']
    cost=checked(bank['cost_ledger']);actual_seconds=math.fsum(seconds)
    assert math.isclose(actual_seconds,cost['native_device_seconds'],rel_tol=0,abs_tol=1e-8)
    assert cost['archived_reference_costs_retained']==old_costs and cost['reused_device_seconds']==0.
    assert cost['authoritative_job_wall_seconds'] is None and cost['remote']['ref']==REF and cost['remote']['version']==1
    assert cost['inventory']['sha256']==bank['inventory']['sha256'] and cost['synthetic'] is False and cost['fantasy'] is False
    guarded=all(v['bridge_stage_qualified'] for v in comparisons.values())
    assert guarded==qualification['eligible_for_independent_promotion_review']
    within=records[1]['both_HH_components_within_bounds']
    return dict(schema='independent_actual_fixed_half_K3_R3_review_v2',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
        reviewer=pin(__file__),completion_record=pin(FINAL/'completion_record.json'),verified_bank=completion['native_bank'],
        qualification=completion['qualification'],source_pins=reg['bindings'],raw_auditor_replayed_in_memory=True,collector_invoked=False,
        all_inventory_files_rehashed=True,inventory_files=len(inventory['files']),inventory_bytes=total,native_proof_counts=dict(counts),
        human_target=human,DT_offset_s=OFFSET,DT_slope=1.,margins=target['margins'],records=records,dual_reference= comparisons,
        both_references_stream_and_source_authenticated=True,original_R1_repeat0_reproduced_exactly=True,actual_repeats_per_image=3,
        R0_replay_not_fourth_observation=True,registered_master_seeds=plan_master_seeds(plan),plan_provenance=plan_provenance,
        previous_reviewer_failure_preserved=pin(IND/'actual_shared_K3_half_R3_review_01/failure.json'),
        original_reviewer_source_preserved=pin(IND/'review_actual_shared_K3_half_R3_01.py'),
        seed_description_erratum='The earlier reviewer/summary incorrectly assumed consecutive seeds. Actual frozen pre-submission plan prescribes the three distinct seeds listed here; native outputs and acceptance rules are unchanged.',
        independently_summed_native_device_seconds=actual_seconds,cost_ledger=bank['cost_ledger'],
        bridge_dual_reference_qualified=guarded,both_HH_components_within_bounds=within,eligible_for_final_R10_review=guarded and within,
        SEM_scope='Three distinct registered master seeds with common paired slots; descriptive seed-bank uncertainty, not an empirical IID proof or population CI.',
        no_new_fit=True,no_new_native_run=True,no_API=True,accepted=False,final_identity_locked=False,final_R10_and_zero_DATA_controls_and_postlock_C1_still_required=True,
        review_CPU_seconds=time.process_time()-cpu,review_wall_seconds=time.monotonic()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion',type=Path,default=FINAL/'completion_record.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists(),'Preserve each prior independent attempt'
    completion,reg,inventory=terminal_inputs(args.completion)
    def no_network(event,values):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):
            raise RuntimeError('Independent R3 review forbids network operations')
    sys.addaudithook(no_network)
    life=load(reg['lifecycle']['path'],'_half_R3_review_lifecycle')
    args.output.mkdir();runtime=args.output/'runtime.json';state=dict(pid=os.getpid(),status='waiting_for_shared_numerical_slot',stages=[])
    try:
        with life.numerical_slot(life._lock_factory(),Path(reg['coordination_root']),state,runtime):
            result=review(completion,reg,inventory,life)
        dest=args.output/'review.json'
        with dest.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps(dict(review=pin(dest),bridge_dual_reference_qualified=result['bridge_dual_reference_qualified'],accepted=False)))
    except BaseException as error:
        with (args.output/'failure.json').open('x',encoding='utf8') as f:json.dump(dict(error=repr(error),source=pin(__file__),no_fit=True,no_API=True),f,indent=2)
        raise


if __name__=='__main__':main()
