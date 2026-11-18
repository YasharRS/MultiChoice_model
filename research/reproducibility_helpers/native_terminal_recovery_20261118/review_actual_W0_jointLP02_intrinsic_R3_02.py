"""Prepared independent W0 joint R3 raw/scalar review; no fits or API.

Run only after the separately registered CPU collection and ingest complete.
Strict native replay uses the unchanged producer verifier with a RAM-only sink;
human means, objective, HH limits and every paired guard use stdlib arithmetic.
"""
import argparse,collections,csv,datetime,hashlib,importlib.util,json,math,os,statistics,sys
from pathlib import Path
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
IND=Path(__file__).resolve().parent
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37');OUT=WORK/'output/filtered_wang_fit_20261118_01'
PLAN=OUT/'W0jR3_monitor_plan_01.json';ROUND=OUT/'W0n3h/4class';PRIOR=OUT/'W0j2/4class'
FINALIZER=IND/'finalize_actual_W0_jointLP02_terminal_cpu_01.py'
RECEIPT=IND/'actual_W0_jointLP02_intrinsic_R3_02_review.json'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
def raw(path):
    path=Path(path)
    if os.name!='nt' or str(path).startswith('\\\\?\\'):
        return path.read_bytes()
    return Path('\\\\?\\'+str(path.resolve())).read_bytes()
def read(path):return json.loads(raw(path))
def pin(path):
    data=raw(path);return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],('Changed pin',receipt['path'])
    return read(receipt['path'])
def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def stats(values):
    variance=statistics.variance(values)
    return dict(values=values,mean=statistics.fmean(values),SD=math.sqrt(variance),SEM=math.sqrt(variance/len(values)),single_repeat_variance=variance)
def manual_score(target,rows,offset):
    groups=collections.defaultdict(list)
    for row in rows:groups[row['noise_level'],row['label']].append(row)
    acc,dt,jsds,bias=[],[],[],[0.]*4
    for cell in target['cells']:
        part=groups[cell['noise_level'],cell['label']]
        response=[sum((r['choice'] if r['choice']>=0 else 4+int(r['timeout']))==c for r in part)/len(part) for c in range(6)]
        unique=[r for r in part if r['choice']>=0];assert unique and all(math.isfinite(r['L_s']+offset) and r['L_s']+offset>0 for r in unique)
        acc.append(abs(response[cell['label']]-cell['choice'][cell['label']]))
        dt.append(abs(statistics.fmean(r['L_s']+offset for r in unique)-cell['DT']))
        middle=[(h+m)/2 for h,m in zip(cell['choice'],response)]
        jsds.append(.5*sum(p*math.log2(p/m) for distribution in (cell['choice'],response) for p,m in zip(distribution,middle) if p))
        for c in range(4):bias[c]+=(response[c]-cell['choice'][c])/len(target['cells'])
    metrics=dict(accuracy_mae=statistics.fmean(acc),DT_mean_mae_s=statistics.fmean(dt),choice_jsd=statistics.fmean(jsds),max_response_bias=max(map(abs,bias)),tie_fraction=sum(r['tie'] for r in rows)/len(rows),timeout_fraction=sum(r['timeout'] for r in rows)/len(rows))
    return dict(J=max(metrics['accuracy_mae']/target['margins']['accuracy'],metrics['DT_mean_mae_s']/target['margins']['DT']),metrics=metrics)
def compare_score(scalar,stored):
    close(scalar['J'],stored['objective']['J'])
    for key,value in scalar['metrics'].items():close(value,stored['metrics'][key])
    assert stored['actual_native_objective'] is True and stored['complete_coverage'] is True


def human_rebuild(target):
    assert target['task']=='4class' and target['images']==720 and target['participants']==20 and target['observations']==14324
    dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
    G=collections.defaultdict(lambda:collections.defaultdict(list));T=collections.defaultdict(lambda:collections.defaultdict(list));people=set();trials=set();pairs=set();C=0
    with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            i,label,noise=int(row['vision_sample_index']),int(row['true_label_vision']),float(row['noise_level']);p=row['subject_id']
            assert row['task']=='4class' and target['image_metadata'][str(i)]==[row['source_id'],noise,label]
            assert row['trial_id'] not in trials and (p,i) not in pairs and row['valid_choice']=='True' and row['valid_DT']=='True'
            trials.add(row['trial_id']);pairs.add((p,i));people.add(p)
            choice=int(row['choice_vision']);DT=float(row['decision_time_s']);assert choice in range(4) and math.isfinite(DT) and DT>0
            G[noise,label][p].append(choice);T[noise,label][p].append(DT);C+=row['valid_C']=='True'
    assert len(trials)==14324 and len(people)==20 and {i for _,i in pairs}==set(range(720)) and C==11117
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];assert set(G[key])==set(T[key])==people
        response=[statistics.fmean(sum(x==c for x in G[key][p])/len(G[key][p]) for p in sorted(people)) for c in range(4)]+[0.,0.]
        for x,y in zip(response,cell['choice']):close(x,y)
        close(statistics.fmean(statistics.fmean(T[key][p]) for p in sorted(people)),cell['DT'])
        assert sum(map(len,G[key].values()))==cell['valid_observations']['choice'] and sum(map(len,T[key].values()))==cell['valid_observations']['DT']
    pooled=checked(target['input_pins']['targets'])['tasks']['4class']
    for key,value in target['margins'].items():close(value,pooled['margins'][key])
    assert target['margins']==dict(DT=0.10453799040460847,accuracy=0.06138055280236431,choice_jsd=0.013043254171499236)


def scalar_stage(state):
    plan=read(PLAN);job=plan['jobs'][0];lock=checked(job['bridge_lock']);target=checked(lock['target']);prepared=checked(plan['prepared']);human_rebuild(target)
    assert prepared['tasks']['4class']['target']['sha256']==lock['target']['sha256']
    assert lock['DT_offset_s']==0.40484409904298024 and lock['DT_slope']==1. and lock['mode']=='retained_reference_after_bounded_no_gain'
    assert lock['selected_reference_repeat_ids']==[0] and lock['selected_R3_endpoints'] is None
    bank=checked(state['native_review']);advance=checked(state['actual_advance']);history=checked(advance['actual_history']);old_history=checked(job['prior_history'])
    assert advance['native_bank']['sha256']==state['native_review']['sha256'] and history['target_sha256']==target['target_sha256'] and history['selected_head_sha256']==lock['selected_head_sha256']
    for old in old_history['records']:
        current=[r for r in history['records'] if r['key']==old['key']];assert len(current)==1 and current[0]==old,'Prior actual history record changed'
    rows=[checked(r['endpoints']) for r in bank['records']];assert len(rows)==2
    request=checked(job['expected_request'])['native_request'];physical=checked(checked(job['deployment'])['plan'])
    expected={(rep,item['index']):(physical['repeats'][rep]['seed'],slot) for rep in range(3) for batch in physical['repeats'][rep]['batches'] for slot,item in enumerate(batch) if item is not None}
    prior_bank_path=PRIOR/'intrinsic_native_review_01/verified_bank.json'
    assert pin(prior_bank_path)['sha256']=='d95c0b9c95bd0968b804999306b93d1c655f52adaa9c8976c4602a0443807d40'
    prior_bank=read(prior_bank_path);summaries=[]
    for record,part,trial in zip(bank['records'],rows,request['trials'],strict=True):
        assert record['intrinsic_parameters']==trial['parameters'] and record['repeat_ids']==[0,1,2] and record['native_controls_eligible'] is True
        assert record['class_gain_spec']==lock['selected_class_gain_spec']==trial['class_gain_spec'] and trial['class_gain_spec']['class_log_gains']==[0.,0.,0.,-0.]
        assert len(part)==2160 and {(r['repeat'],r['index']) for r in part}==set(expected) and {r['native_seed'] for r in part}=={2026110201}
        assert all(len({(r['native_seed'],r['slot']) for r in part if r['index']==i})==3 for i in range(720))
        for r in part:
            assert (r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] and r['slot']==r['expected_slot']
            assert r['total_neurons']==4000 and r['geometry_sha256']==lock['geometry']['geometry_sha256'] and r['native_protocol_sha256']==lock['native_protocol']['protocol_sha256']
            assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
            assert r['choice'] in (-1,0,1,2,3) and type(r['tie']) is bool and type(r['timeout']) is bool and not(r['tie'] and r['timeout']) and ((r['choice']>=0)==(not(r['tie'] or r['timeout'])))
        prior=[r for r in prior_bank['records'] if r['intrinsic_parameters']==record['intrinsic_parameters'] and r['class_gain_spec']==record['class_gain_spec']]
        assert len(prior)==1 and [r for r in part if r['repeat']==0]==checked(prior[0]['endpoints'])
        scalar=manual_score(target,part,lock['DT_offset_s']);actual=[r for r in history['records'] if r['parameters']==record['intrinsic_parameters'] and r['repeat_ids']==[0,1,2]]
        assert len(actual)==1;compare_score(scalar,checked(actual[0]['score']));summaries.append(dict(id=record['id'],parameters=record['intrinsic_parameters'],**scalar,actual_paths=2160,repeat_ids=[0,1,2]))
    assert {(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows[0]}=={(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows[1]}
    per_repeat=[]
    for rep in (0,1,2):
        left=manual_score(target,[r for r in rows[0] if r['repeat']==rep],lock['DT_offset_s']);right=manual_score(target,[r for r in rows[1] if r['repeat']==rep],lock['DT_offset_s'])
        per_repeat.append(dict(repeat=rep,reference=left,candidate=right,J_delta=right['J']-left['J'],guard_deltas={n:right['metrics'][n]-left['metrics'][n] for n in GUARDS}))
    J=stats([r['J_delta'] for r in per_repeat]);guards={n:stats([r['guard_deltas'][n] for r in per_repeat]) for n in GUARDS}
    delta=summaries[1]['J']-summaries[0]['J'];aggregate={n:summaries[1]['metrics'][n]-summaries[0]['metrics'][n] for n in GUARDS}
    mean_pass=delta < -1e-6 and J['mean'] < -1e-6 and all(aggregate[n]<=1e-12 and guards[n]['mean']<=1e-12 for n in GUARDS)
    resolved=J['mean']+J['SEM'] < -1e-6 and all(guards[n]['mean']+guards[n]['SEM']<=1e-12 for n in GUARDS)
    previous=read(PRIOR/'intrinsic_advance_01/advance.json')['decision']['actual_R3_reviews'];reviews=advance['decision']['actual_R3_reviews']
    assert len(previous)==2 and len(reviews)==3 and {p['sha256'] for p in previous}<={p['sha256'] for p in reviews}
    for old in previous:assert checked(old)==checked(next(p for p in reviews if p['sha256']==old['sha256']))
    matches=[(p,checked(p)) for p in reviews if checked(p)['intrinsic_parameters']==bank['records'][1]['intrinsic_parameters']];assert len(matches)==1
    storedpin,stored=matches[0];close(stored['aggregate_J_delta'],delta)
    compare_score(summaries[0],stored['aggregate_reference']);compare_score(summaries[1],stored['aggregate_candidate'])
    for name in GUARDS:
        close(stored['aggregate_guard_deltas'][name],aggregate[name])
        for key in ('mean','SD','SEM','single_repeat_variance'):close(stored['paired_guards'][name][key],guards[name][key])
        for x,y in zip(stored['paired_guards'][name]['values'],guards[name]['values']):close(x,y)
    for key in ('mean','SD','SEM','single_repeat_variance'):close(stored['paired_J'][key],J[key])
    for x,y in zip(stored['paired_J']['values'],J['values']):close(x,y)
    for a,b in zip(per_repeat,stored['per_repeat'],strict=True):
        assert a['repeat']==b['repeat'];compare_score(a['reference'],b['reference']);compare_score(a['candidate'],b['candidate']);close(a['J_delta'],b['J_delta'])
        for name in GUARDS:close(a['guard_deltas'][name],b['guard_deltas'][name])
    assert stored['all_five_guards_qualified']==all(aggregate[n]<=1e-12 and guards[n]['mean']<=1e-12 for n in GUARDS)
    assert stored['aggregate_and_paired_J_improve']==(delta < -1e-6 and J['mean'] < -1e-6)
    assert stored['descriptive_mean_plus_one_SEM_screen_resolved']==resolved and stored['paired_uncertainty_review_passed']==(mean_pass and resolved)
    within=summaries[1]['metrics']['accuracy_mae']<=target['margins']['accuracy'] and summaries[1]['metrics']['DT_mean_mae_s']<=target['margins']['DT']
    assert stored['both_HH_components_within_bounds']==within and stored['eligible_for_final_R10_review']==(within and mean_pass and resolved)
    design=stored['sampling_design'];assert design['actual_paths']==design['expected_paths']==2160 and design['image_count']==720 and design['repeat_ids']==[0,1,2]
    assert design['unique_physical_seed_count']==1 and design['physical_seeds']==[2026110201] and design['unique_seedslot_perimage_histogram']=={'3':720}
    assert design['all_images_have_distinct_actual_streams_across_repeats'] is True and design['iid_master_seed_assumption_empirically_established'] is False
    assert advance['accepted'] is False and advance['final_identity_locked'] is False and stored['final_fit_accepted'] is False and stored['final_R10_still_required'] is True
    for event in old_history.get('events',[]):assert event in history.get('events',[]),'Prior native account/cost event lost'
    return dict(human_target_rebuilt_with_stdlib_only=True,producer_score_functions_imported=False,human_rows=14324,participants=20,human_cells=20,valid_C_rows=11117,fixed_offset_s=lock['DT_offset_s'],fixed_slope=1.,margins=target['margins'],records=summaries,aggregate_J_delta=delta,aggregate_guard_deltas=aggregate,per_repeat=per_repeat,paired_J=J,paired_guards=guards,all_five_guards_nonworse=all(aggregate[n]<=1e-12 and guards[n]['mean']<=1e-12 for n in GUARDS),descriptive_mean_plus_SEM_resolved=resolved,both_HH_components_within_bounds=within,eligible_for_final_R10_review=within and mean_pass and resolved,sampling_design=design,sampling_note='ONE actual masterseed2026110201 with THREE rotated physical slots per image. SEM describes this conditional stream bank; not three independent master seeds, an IID proof, a human-population CI, or final R10.',prior_R1_R0_exact=True,preserved_previous_R3_reviews=2,prior_actual_history_preserved=True,stored_R3_review=storedpin,decision=advance['decision'],next_request=advance.get('next_request'),accepted=False)


def review_body(args):
    assert not RECEIPT.exists(),'Immutable independent review exists'
    def network_guard(event,values):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('Independent W0 review forbids network operations')
    sys.addaudithook(network_guard)
    completion=read(args.completion_record);registration=checked(completion['inputs']['registration'])
    assert registration['finalizer']['sha256']==pin(FINALIZER)['sha256']
    helper=load_module(FINALIZER,'_W0_finalization_completion');state=helper.verify_completion_record(args.completion_record)
    source=REPO/'tools/intrinsic_filtered_wang_gpu.py';assert pin(source)['sha256']=='422248e6505f5f3840259aa5dbd038d133f8cb8eb3179dea24dda02e9b9464e8'
    sys.path.insert(0,str(REPO));producer=load_module(source,'_W0_independent_raw_replay');original,code=producer.collector_function();memory={}
    def ram_save(path,value):
        value=json.loads(json.dumps(value,allow_nan=False));data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();memory[str(Path(path).resolve())]=value
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest())
    marker='    from tools.propose_final_wang_fit import save';assert code.count(marker)==code.count('    output.mkdir(parents=True)')==1
    code=code.replace(marker,marker+'\n    save = _ram_save').replace('    output.mkdir(parents=True)','    # Independent RAM-only output sink.')
    namespace=dict(original.__globals__,_ram_save=ram_save);exec(compile(code,str(source)+':RAM_review','exec'),namespace)
    job=read(PLAN)['jobs'][0];deployment=checked(job['deployment']);virtual=IND/'_RAM_ONLY_W0_JOINT_R3_REVIEW';assert not virtual.exists()
    bank=namespace['collect'](BASE,Path(job['deployment']['path']),Path(state['terminal_inventory']['path']),virtual);saved=checked(state['native_review'])
    assert len(bank['records'])==len(saved['records'])==2
    for actual,stored in zip(bank['records'],saved['records'],strict=True):
        assert memory[actual['endpoints']['path']]==checked(stored['endpoints']) and memory[actual['native_validation']['path']]==checked(stored['native_validation'])
        for key in stored.keys()-{'endpoints','native_validation'}:assert actual[key]==stored[key],key
    cost=checked(saved['cost_ledger']);assert memory[bank['cost_ledger']['path']]==cost and bank['source_identity']==saved['source_identity'] and bank['inventory']==saved['inventory']
    from tools import review_wang_accuracy_dt_native as audit
    archive,_=audit.complete_inventory(state['terminal_inventory']['path'],Path(job['deployment']['path']).parent,dict(ref=helper.REF,version=1,owner='aahm18766',job=deployment['job']['job']))
    uploaded=audit.verified_uploaded_overlay(deployment);cache=json.loads(uploaded.get('import_native_cache.json',b'{"parents": []}'));assert not cache['parents']
    proofs=[n for n in archive.verified if n.startswith('wang_fit/native/trials/') and n.endswith('/verified.json')]
    counts=collections.Counter('data' if '/batch-' in n else 'control' for n in proofs);assert counts==dict(data=216,control=12)
    seconds=math.fsum(read(archive.verified[n])['native_end']-read(archive.verified[n])['native_start'] for n in proofs)
    assert math.isclose(seconds,cost['native_device_seconds'],rel_tol=0,abs_tol=1e-9);close(cost['reused_native_device_seconds'],0.)
    assert cost['remote']==dict(ref=helper.REF,version=1,owner='aahm18766',job=deployment['job']['job']) and cost['completed_full_corpus_trials']==2 and cost['synthetic'] is False and cost['fantasy'] is False
    assert cost['authoritative_job_wall_seconds'] is None or cost['authoritative_job_wall_seconds']>=0
    science=scalar_stage(state)
    review=dict(schema='independent_actual_W0_jointLP02_intrinsic_R3_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=pin(__file__),finalizer=pin(FINALIZER),completion_record=pin(args.completion_record),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],verified_bank=state['native_review'],actual_advance=state['actual_advance'],original_admission=state['inputs']['original_admission'],raw_native_checks=dict(all2x720x3_endpoints_exact=True,all_validation_JSON_exact=True,strict_greater25Hz_redecoded=True,geometry4000_and_500ms_protocol_verified=True,paired_seedslot_and_nominal_controls_verified=True,fresh_kinetic_and_distinct_dualGPU_replay_verified=True,batch_counts=dict(counts),no_imported_cache=True),cost=cost,scientific=science,no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf8',newline='\n') as stream:json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=science,cost=cost),allow_nan=False))


def main(args):
    helper=load_module(FINALIZER,'_W0_shared_review_slot');common=helper.lifecycle()
    runtime=IND/'W0_joint_R3_review_runtime_02';assert not runtime.exists(),'Preserve any previous independent review attempt'
    runtime.mkdir();state_path=runtime/'runtime.json'
    state=dict(schema='W0_joint_R3_independent_review_runtime_v1',pid=os.getpid(),status='waiting_for_shared_numerical_slot',started_at=common.now(),stages=[],accepted=False)
    common.save_state(state_path,state)
    try:
        controller=read(OUT/'W0n3h/controller.json');factory=common._lock_factory()
        with common.numerical_slot(factory,Path(controller['runtime']['coordination_root']),state,state_path):
            state['status']='reviewing_raw_and_scalar';common.save_state(state_path,state)
            review_body(args)
            state.update(status='independent_review_passed',receipt=pin(RECEIPT),finished_at=common.now());common.save_state(state_path,state)
    except BaseException as error:
        state.update(status='review_failure_preserved',error=repr(error),finished_at=common.now());common.save_state(state_path,state);raise
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--completion-record',type=Path,required=True);main(parser.parse_args())
