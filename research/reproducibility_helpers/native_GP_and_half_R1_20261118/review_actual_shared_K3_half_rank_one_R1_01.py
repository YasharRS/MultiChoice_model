"""Independent stdlib R1 science/cost replay; no fitting, native replay or API."""
import collections,csv,datetime,hashlib,importlib.util,json,math,os,statistics,sys
from pathlib import Path
sys.dont_write_bytecode=True
IND=Path(__file__).resolve().parent;OUT=IND.with_name('filtered_wang_fit_20261118_01')
BANK=OUT/'shared_K3_rank_one_half_finalizer_01/verified_01/verified_bank.json'
RECEIPT=IND/'actual_shared_K3_half_rank_one_R1_review_01.json'
SCORER=IND/'review_actual_K3_jointLP02_exploratory_intrinsic_R3_03.py'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')

def human_rebuild(m,target):
    human=target['input_pins']['dataset'];assert m.pin(human['path'])['sha256']==human['sha256']
    G=collections.defaultdict(lambda:collections.defaultdict(list));T=collections.defaultdict(lambda:collections.defaultdict(list));people=set();trials=set();pairs=set()
    with Path(human['path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            i,label,noise=int(row['vision_sample_index']),int(row['true_label_vision']),float(row['noise_level']);p=row['subject_id']
            assert row['task']=='3class' and target['image_metadata'][str(i)]==[row['source_id'],noise,label]
            assert row['trial_id'] not in trials and (p,i) not in pairs and row['valid_choice']=='True' and row['valid_DT']=='True'
            trials.add(row['trial_id']);pairs.add((p,i));people.add(p)
            choice=int(row['choice_vision']);DT=float(row['decision_time_s']);assert choice in range(3) and math.isfinite(DT) and DT>0
            G[noise,label][p].append(choice);T[noise,label][p].append(DT)
    assert len(trials)==target['observations']==10785 and len(people)==target['participants']==20 and {i for _,i in pairs}==set(range(540))
    for cell in target['cells']:
        key=cell['noise_level'],cell['label'];assert set(G[key])==set(T[key])==people
        response=[statistics.fmean(sum(x==c for x in G[key][p])/len(G[key][p]) for p in sorted(people)) for c in range(3)]+[0.,0.]
        for x,y in zip(response,cell['choice']):m.close(x,y)
        m.close(statistics.fmean(statistics.fmean(T[key][p]) for p in sorted(people)),cell['DT'])
        assert sum(map(len,G[key].values()))==cell['valid_observations']['choice'] and sum(map(len,T[key].values()))==cell['valid_observations']['DT']
    return dict(rows=10785,participants=20,cells=15,images=540,means='Equal participant weights within class x noise, then equal condition weights',dataset=human)

def main():
    assert not RECEIPT.exists(),'Immutable review already exists'
    def guard(event,args):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('No network in independent science review')
    sys.addaudithook(guard)
    assert hashlib.sha256(SCORER.read_bytes()).hexdigest()=='29825a31eaaaae68e3baa371af7ae149dd37d2ca17ec7bdcb973ff11c646b663'
    spec=importlib.util.spec_from_file_location('_K3_proven_stdlib_score',SCORER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    assert m.pin(BANK)['sha256']=='38c5ea735c6cd2b8fec4848046c8f7f2e5c14c3d7742c547ffa269a97c52ec43'
    bank=m.read(BANK);assert bank['schema']=='shared_K3_connector_verified_native_bank_v1' and bank['status']=='independently_verified_native_bank' and bank['accepted'] is False
    admission_path=BANK.with_name('half_amplitude_collection_admission.json');admission=m.read(admission_path)
    assert admission['authoritative_terminal_status']=='COMPLETE' and admission['amplitude']==.5
    assert admission['all_original_inventory_raw_physics_replay_control_seedslot_and_score_checks_completed'] is True
    assert admission['verified_bank']['sha256']==m.pin(BANK)['sha256'] and admission['scientific_guards_relaxed'] is False
    for receipt in (admission['support_source'],admission['collector_wrapper'],admission['original_collector']):m.checked(receipt) if Path(receipt['path']).suffix=='.json' else m.pin(receipt['path'])['sha256']==receipt['sha256']
    for key in ('source','core_source','deployment','local_preparation','official_attestation','input_manifest','study','prepared_run','target'):
        receipt=bank[key];assert m.pin(receipt['path'])['sha256']==receipt['sha256'],key
    target=m.checked(bank['target']);human=human_rebuild(m,target);deployment=m.checked(bank['deployment']);manifest=m.checked(bank['input_manifest']);identity=deployment['request']['input_identity']
    assert identity==manifest['identity'] and identity['DT_offset_s']==0.59814051609296 and identity['DT_slope']==1.
    assert identity['geometry']['total_neurons']==3000 and identity['native_protocol']['threshold_hz']==25. and identity['native_protocol']['stimulus_duration_ms']==500.
    for receipt in manifest['payloads'].values():assert m.pin(receipt['path'])['sha256']==receipt['sha256']
    reference=m.checked(bank['archived_reference_provenance']['working']['endpoints']);reference=[r for r in reference if r['repeat']==0]
    original=m.checked(bank['archived_reference_provenance']['original_neutral']['endpoints']);original=[r for r in original if r['repeat']==0]
    physical=m.checked(deployment['plan']);expected={(0,item['index']):(physical['repeats'][0]['seed'],slot) for batch in physical['repeats'][0]['batches'] for slot,item in enumerate(batch) if item is not None}
    rows=[m.checked(r['endpoints']) for r in bank['records']];assert rows[0]==reference and len(rows)==2
    for part in [original,*rows]:
        assert len(part)==540 and {(r['repeat'],r['index']) for r in part}==set(expected)
        for r in part:
            assert (r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] and r['total_neurons']==3000 and r['geometry_sha256']==identity['geometry']['geometry_sha256'] and r['native_protocol_sha256']==identity['native_protocol']['protocol_sha256']
            assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
            assert r['choice'] in (-1,0,1,2) and not(r['tie'] and r['timeout']) and ((r['choice']>=0)==(not(r['tie'] or r['timeout'])))
            if r['choice']>=0:assert math.isfinite(r['L_s']) and r['L_s']>=0
    scores=[m.manual_score(target,part,identity['DT_offset_s']) for part in rows];neutral=m.manual_score(target,original,identity['DT_offset_s']);m.compare_score(neutral,m.checked(bank['archived_original_neutral_R0_score']))
    comparisons=[]
    for record,part,score in zip(bank['records'],rows,scores,strict=True):
        assert record['repeat_ids']==[0] and record['class_gain_spec']==identity['class_gain_spec'] and record['intrinsic_parameters']==identity['intrinsic_parameters']
        m.compare_score(score,m.checked(record['score']));validation=m.checked(record['native_validation']);assert validation['complete_27_DATA_plus_two_nominal_controls'] and validation['actual_native_execution']
        dual={}
        for name,baseline in [('paired_working_reference',scores[0]),('archived_original_neutral_R0',neutral)]:
            gd={g:score['metrics'][g]-baseline['metrics'][g] for g in GUARDS};delta=score['J']-baseline['J'];saved=record['comparisons'][name]
            m.close(delta,saved['J_delta'])
            for g,v in gd.items():m.close(v,saved['guard_deltas'][g])
            passed=all(v<=1e-12 for v in gd.values());assert saved['all_five_point_guards_nonworse']==passed and saved['actual_R1_J_improved']==(delta < -1e-6)
            assert saved['paired_R3_or_R10_uncertainty_available'] is False and saved['promotion_qualified'] is False
            dual[name]=dict(J_delta=delta,guard_deltas=gd,all_five_point_guards_nonworse=passed)
        within=score['metrics']['accuracy_mae']<=target['margins']['accuracy'] and score['metrics']['DT_mean_mae_s']<=target['margins']['DT'];assert within==record['both_HH_components_within_bounds']
        comparisons.append(dict(role=record['role'],repeat_ids=[0],actual_paths=540,J=score['J'],metrics=score['metrics'],both_HH_components_within_bounds=within,unique_decisions=sum(r['choice']>=0 for r in part),ties=sum(r['tie'] for r in part),timeouts=sum(r['timeout'] for r in part),correct_choices=sum(r['choice']==r['label'] for r in part),comparisons=dual))
    inventory=m.checked(bank['inventory']);assert inventory['session_status']=='COMPLETE' and inventory['backup_complete'] is True and inventory['listing_stale'] is False and inventory['available_files']==inventory['downloaded_files']==len(inventory['files'])==330
    proofs=[];total=0
    for row in inventory['files']:
        actual=m.pin(row['local_path']);assert actual['sha256']==row['sha256'] and actual['bytes']==row['size_bytes'];total+=actual['bytes']
        if row['name'].startswith('wang_fit/native/trials/') and row['name'].endswith('/verified.json'):proofs.append(row)
    counts=collections.Counter('DATA' if '/batch-' in row['name'] else 'control' for row in proofs);assert counts==dict(DATA=54,control=4)
    seconds=math.fsum((lambda x:x['native_end']-x['native_start'])(m.read(row['local_path'])) for row in proofs);cost=m.checked(bank['cost_ledger'])
    assert math.isclose(seconds,cost['native_device_seconds'],rel_tol=0,abs_tol=1e-9) and cost['reused_device_seconds']==0. and cost['authoritative_job_wall_seconds'] is None
    assert cost['inventory']['sha256']==bank['inventory']['sha256'] and cost['remote']['ref']==deployment['job']['kernel_slug'] and cost['remote']['version']==1 and cost['synthetic'] is False and cost['fantasy'] is False
    for receipt in cost['archived_reference_costs_retained']:m.checked(receipt)
    before={r['index']:r for r in rows[0]};after={r['index']:r for r in rows[1]};changed=[i for i in before if (before[i]['choice'],before[i]['tie'],before[i]['timeout'])!=(after[i]['choice'],after[i]['tie'],after[i]['timeout'])]
    changed_summary=dict(outcome_changed_images=len(changed),new_ties=[i for i in before if not before[i]['tie'] and after[i]['tie']],resolved_ties=[i for i in before if before[i]['tie'] and not after[i]['tie']],outcome_transition_counts=dict(collections.Counter(str(before[i]['choice'])+' -> '+str(after[i]['choice']) for i in changed)))
    review=dict(schema='independent_actual_shared_K3_half_rank_one_R1_science_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=m.pin(__file__),verified_bank=m.pin(BANK),half_collection_admission=m.pin(admission_path),authoritative_terminal_status='COMPLETE',amplitude=.5,collector_original_raw_audit_reused_without_rerun=True,stdlib_score_machinery=m.pin(SCORER),human_target=human,target=bank['target'],DT_offset_s=identity['DT_offset_s'],DT_slope=1.,margins=target['margins'],reference_R0_exact=True,original_neutral_R0_compared=True,same_paired_physical_seedslots=True,records=comparisons,relative_R1_J_reduction_percent=100*(scores[0]['J']-scores[1]['J'])/scores[0]['J'],all_330_inventory_files_rehashed=True,inventory_bytes=total,native_proof_counts=dict(counts),cost=cost,independently_summed_native_device_seconds=seconds,changed_images=changed_summary,R1_only=True,repeat_SEM_available=False,R3_uncertainty_review_available=False,all_five_point_guards_against_working_passed=comparisons[1]['comparisons']['paired_working_reference']['all_five_point_guards_nonworse'],promotion_qualified=False,accepted=False,new_fits=0,new_native_runs=0,remote_operations=0,source_pins={k:bank[k] for k in ('source','core_source','deployment','input_manifest','study','prepared_run')})
    with RECEIPT.open('x',encoding='utf8',newline='\n') as stream:json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=m.pin(RECEIPT),relative_R1_J_reduction_percent=review['relative_R1_J_reduction_percent'],records=comparisons,changed_images=changed_summary,native_device_seconds=seconds),allow_nan=False))
if __name__=='__main__':main()
