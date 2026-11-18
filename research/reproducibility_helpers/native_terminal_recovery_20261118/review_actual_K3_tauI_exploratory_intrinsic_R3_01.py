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
ROUND=OUT/'K3b/3class'
ADVANCE_ROOT=ROUND/'intrinsic_advance_01'
RECEIPT=IND/'actual_K3_tauI_exploratory_intrinsic_R3_01_review.json'
PLAN=OUT/'K3b_monitor_plan_01.json'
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
    import csv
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
    P=[r['intrinsic_parameters'] for r in bank['records']];assert P[0]==reference['current_intrinsic_parameters'];close(P[0]['inhibitory_tau_ms'],10.);close(P[1]['inhibitory_tau_ms'],10.5)
    assert all(P[0][key]==P[1][key] for key in P[0] if key!='inhibitory_tau_ms')
    assert all(r['class_gain_spec']==reference['working_class_gain_spec'] for r in bank['records'])
    assert reference['working_class_gain_spec']['class_log_gains']==[0.,.05,-.05] and reference['working_class_gain_spec']['clean_train_q95_fixed'] is True
    physical=checked(checked(job['deployment'])['plan']);expected={(rep,item['index']):(physical['repeats'][rep]['seed'],slot) for rep in range(3) for batch in physical['repeats'][rep]['batches'] for slot,item in enumerate(batch) if item is not None}
    streams=[]
    for rows in (original,working,candidate):
        assert len(rows)==1620 and {(r['repeat'],r['index']) for r in rows}==set(expected)
        assert len({r['native_seed'] for r in rows})==3
        assert all((r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] and r['total_neurons']==3000 and r['geometry_sha256']==reference['geometry']['geometry_sha256'] and r['native_protocol_sha256']==reference['native_protocol']['protocol_sha256'] for r in rows)
        for row in rows:
            assert row['choice'] in (-1,0,1,2) and not(row['tie'] and row['timeout']) and ((row['choice']>=0)==(not(row['tie'] or row['timeout'])))
            if row['choice']>=0:assert row['L_s'] is not None and math.isfinite(row['L_s']) and row['L_s']>=0
        streams.append({(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in rows})
    assert streams[0]==streams[1]==streams[2]
    oldR1=read(OUT/'K3_exploratory_controller_01/3class/intrinsic_native_review_01/verified_bank.json')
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
    reviewpins=advance['decision']['actual_R3_reviews'];assert len(reviewpins)==2;matches=[(p,checked(p)) for p in reviewpins if checked(p)['intrinsic_parameters']==P[1]];assert len(matches)==1;storedpin,stored=matches[0]
    for name,result in independent.items():
        saved=stored[name];compare_score(result['candidate'],saved['aggregate_candidate']);compare_score(result['reference'],saved['aggregate_reference']);close(result['aggregate_J_delta'],saved['aggregate_J_delta'])
        for guard,value in result['aggregate_guard_deltas'].items():close(value,saved['aggregate_guard_deltas'][guard])
        for calculated,savedstats in [(result['paired_J'],saved['paired_J'])]+[(result['paired_guards'][n],saved['paired_guards'][n]) for n in guards]:
            for key in ('mean','SD','SEM','single_repeat_variance'):close(calculated[key],savedstats[key])
            for x,y in zip(calculated['values'],savedstats['values']):close(x,y)
        assert result['guards_passed']==saved['unchanged_five_guard_and_mean_plus_SEM_rules_passed']
    guarded=all(x['guards_passed'] for x in independent.values());finalscore=independent['working_head_theta0']['candidate'];within=finalscore['metrics']['accuracy_mae']<=target['margins']['accuracy'] and finalscore['metrics']['DT_mean_mae_s']<=target['margins']['DT'];eligible=guarded and within
    assert stored['dual_reference_all_promotion_guards_passed']==guarded and stored['both_HH_components_within_bounds']==within and stored['eligible_for_final_R10_review']==eligible
    assert stored['accepted'] is False and stored['head_noninferiority_qualified'] is False and advance['accepted'] is False and advance['final_identity_locked'] is False
    oldbank=read(OUT/'K3_exploratory_R3_controller_01/3class/intrinsic_native_review_01/verified_bank.json');oldrows=[checked(r['endpoints']) for r in oldbank['records']];assert oldrows[0]==working and oldbank['records'][1]['intrinsic_parameters']['inhibition_scale']==1.05;oldinh=manual_score(target,oldrows[1],reference['DT_offset_s'])
    next_request=checked(advance['next_request']) if advance.get('next_request') else None
    if next_request:
        assert next_request['accepted'] is False and next_request['head_noninferiority_qualified'] is False and next_request['admitted_for_exploration_only'] is True and history['next_request']==advance['next_request']
        assert next_request['native_request']['filtered_target_sha256']==target['target_sha256'] and all(t['class_gain_spec']==reference['working_class_gain_spec'] for t in next_request['native_request']['trials'])
    return dict(human_target_rebuilt_with_stdlib_only=True,producer_score_functions_imported=False,human_rows=10785,participants=20,human_cells=15,endpoint_valid_counts=target['endpoint_valid_counts'],margins=target['margins'],fixed_offset_s=reference['DT_offset_s'],fixed_slope=1.,only_parameter_changed='inhibitory_tau_ms10 to10.5',fixed_class_log_gains=reference['working_class_gain_spec']['class_log_gains'],old_failed_qualification_preserved=True,head_noninferiority_qualified=False,records=results,dual_reference_paired_independent=independent,dual_reference_guards_passed=guarded,both_HH_components_within_bounds=within,eligible_for_final_R10_review=eligible,stored_R3_review=storedpin,comparison_to_old_inhibition=dict(old_actual=oldinh,tauI_minus_inhibition_J=finalscore['J']-oldinh['J'],tauI_minus_inhibition_metrics={k:finalscore['metrics'][k]-oldinh['metrics'][k] for k in guards+('DT_mean_mae_s',)}),decision=advance['decision'],next_request=advance.get('next_request'),next_kind=next_request.get('kind') if next_request else None,sampling_note='3 distinct masterseeds; exact paired physicalslots/image original, working and candidate.',no_optimizer_invoked=True,accepted=False)

def main():
    assert not RECEIPT.exists(),'Immutable independent review already exists'
    prior_review=read(IND/'actual_K3_exploratory_intrinsic_round_01_review.json')
    assert pin(OLD)['sha256']==prior_review['reviewer']['sha256']
    assert pin(IND/'review_actual_W0_intrinsic_round_01.py')['sha256']==prior_review['pin_reader']['sha256']
    state=read(OUT/'K3b/controller.json')['tasks']['3class']
    assert state['status']=='COMPLETE' and state['native_review'] is not None
    assert state['stage']=='intrinsic_round_ingested','Wait for the existing controller, no partial score claims'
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
    assert deployment['job']['kernel_slug']=='hmohammadi03/t11-explore-primary-18e402344252'
    virtual=RECEIPT.with_name('_RAM_ONLY_K3_CIRCUIT_R3_REVIEW');assert not virtual.exists()
    print('Rehashing complete actual K3 tauI R3 inventory and replaying raw proofs',flush=True)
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
    assert len(inventory_rows := checked(state['terminal_inventory'])['files'])==1445
    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--scalar'],cwd=REPO,capture_output=True,text=True,timeout=120)
    assert child.returncode==0,child.stderr[-5000:];scientific=json.loads(child.stdout)
    inventory=checked(state['terminal_inventory'])
    review=dict(schema='independent_actual_K3_tauI_exploratory_intrinsic_R3_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=pin(__file__),unchanged_previous_review_machinery=pin(OLD),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],verified_bank=state['native_review'],actual_advance=actual_advance,original_controller_stage=state['stage'],short_path_ingest_recovery_used=False,inventory=dict(all_published_files_rehashed=True,file_count=len(inventory['files']),verified_bytes=sum(r['size_bytes'] for r in inventory['files']),backup_complete=True,session_status='COMPLETE'),raw_native_checks=dict(all2x540x3_endpoints_exact=True,all_validation_JSON_exact=True,cost_ledger_exact=True,strict_greater25Hz_redecoded=True,geometry3000_and_500ms_protocol_verified=True,actual_seedslot_streams_and_nominal_controls_verified=True,fresh_dualGPU_kinetic_replay_verified=True,batch_counts=dict(counts)),cost=cost,scientific=scientific,no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf8',newline='\n') as stream:json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=scientific,cost=cost),allow_nan=False))

if __name__=='__main__':
    if '--scalar' in sys.argv:print(json.dumps(scalar_stage(),allow_nan=False))
    else:main()