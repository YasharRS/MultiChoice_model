"""Independent actual GP R1 scoring/coverage/cost review; no fit or API."""
import collections,hashlib,importlib.util,json,math,os,statistics,sys
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
RUN=OUT/'W0_post_bottleneck_GP_finalizer_01'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
def raw(path):
    p=str(Path(path).resolve());return Path('\\\\?\\'+p if os.name=='nt' and not p.startswith('\\\\?\\') else p).read_bytes()
def read(path):return json.loads(raw(path))
def pin(path):
    b=raw(path);return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main(registration):
    reg=read(registration);assert reg["local_readonly_diagnostic_only"] and pin(__file__)["sha256"]==reg["source"]["sha256"]
    CPU_START=__import__("time").process_time();WALL_START=__import__("time").monotonic()
    target_path=Path(reg['output'])/'report.json';assert not target_path.parent.exists();target_path.parent.mkdir()
    def network_guard(event,args):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('Independent terminal review forbids network')
    sys.addaudithook(network_guard)
    scalar=load(IND/'review_actual_W0_jointLP02_intrinsic_R3_02.py','_independent_actual_GP_W0_arithmetic')
    complete=read(RUN/'completion_record.json');assert complete['status']=='native_bank_verified_actual_cost_ingested' and complete['accepted'] is False
    bank=checked(complete['native_bank']);assert complete['native_bank']['sha256']=='8d68c5a7053ae7edecdd5d9fc3f6965b9fb9379709ebf21b3d57579d9ece7137'
    reg=checked(complete['registration']);assert reg['ref']=='aahm18766/w0-intrinsic-c358f4261792'
    doc=checked(bank['deployment']);assert doc['job']['kernel_slug']==reg['ref'] and doc['submission']['version_number']==1
    assert doc['dataset']['is_private'] is True and doc['dataset']['version']==1 and doc['parents']==[]
    assert doc['source_fingerprint']==doc['submission']['source_fingerprint'] and len(doc['source_fingerprint'])==64
    checked(doc['notebook'])
    preparation=read(Path(bank['deployment']['path']).with_name('local_preparation.json'))
    for r in preparation['source_modules'].values():assert pin(r['path'])['sha256']==r['sha256']
    lock=checked(bank['bridge_lock']);target=checked(lock['target']);scalar.human_rebuild(target)
    assert lock['DT_slope']==1. and lock['DT_offset_s']==.40484409904298024 and lock['geometry']['total_neurons']==4000
    assert bank['selected_head_sha256']==lock['selected_head_sha256']=='85864481a13db182f66e40c4bc2fc8d4ef73a1cae2274e491c301e97e5ea591d'
    request=checked(reg['expected_request']);assert doc['request']==request['native_request'] and doc['request']['task']=='4class'
    inventory=checked(bank['inventory']);assert inventory['session_status']=='COMPLETE' and inventory['ref']==reg['ref'] and inventory['version_number']==1
    assert inventory['backup_complete'] is True and inventory['listing_stale'] is False and not inventory['errors']
    assert inventory['available_files']==inventory['downloaded_files']==len(inventory['files'])==402
    total=0;proofs=[]
    for row in inventory['files']:
        receipt=pin(row['local_path']);assert receipt['sha256']==row['sha256'] and receipt['bytes']==row['size_bytes']
        total+=receipt['bytes']
        if row['name'].startswith('wang_fit/native/trials/') and row['name'].endswith('/verified.json'):proofs.append(row)
    counts=collections.Counter('control' if '/control-' in r['name'] else 'DATA' for r in proofs);assert counts==dict(DATA=72,control=4)
    cost=checked(bank['cost_ledger']);seconds=math.fsum((lambda x:x['native_end']-x['native_start'])(read(r['local_path'])) for r in proofs)
    close(seconds,cost['native_device_seconds']);assert cost['reused_native_device_seconds']==0 and cost['authoritative_job_wall_seconds'] is None and not cost['synthetic'] and not cost['fantasy']
    for stage in complete['stages']:
        assert stage['exit_code']==stage['launcher_exit_code']==stage['worker_exit_code']==0
        assert stage['launcher_confirmed_exited'] and stage['worker_confirmed_exited'] and stage['process_receipts_immutable']
        guard=checked(stage['network_guard']);assert guard['network_disabled'] and guard['pid']==stage['worker_pid'] and guard['stage_nonce']==stage['stage_nonce']
    rows=[checked(r['endpoints']) for r in bank['records']];assert len(rows)==2
    plan=checked(doc['plan']);expected={(0,item['index']):(plan['repeats'][0]['seed'],slot) for batch in plan['repeats'][0]['batches'] for slot,item in enumerate(batch['items'] if isinstance(batch,dict) else batch) if item is not None}
    for record,part,trial in zip(bank['records'],rows,doc['request']['trials'],strict=True):
        assert record['repeat_ids']==[0] and record['intrinsic_parameters']==trial['parameters'] and record['class_gain_spec']==trial['class_gain_spec']
        assert record['native_controls_eligible'] and record['geometry_sha256']==lock['geometry']['geometry_sha256'] and record['protocol_sha256']==lock['native_protocol']['protocol_sha256']
        validation=checked(record['native_validation'])
        assert all(validation[k] for k in ('kinetic_and_dual_gpu_replay_passed','runtime_schedule_and_parameters_verified','strict_25_hz_redecoded','seed_slot_and_full_coverage_verified','baseline_selected_replay_passed'))
        assert len(part)==720 and {(r['repeat'],r['index']) for r in part}==set(expected)
        for r in part:
            assert (r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] and r['total_neurons']==4000
            assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
            assert r['choice'] in (-1,0,1,2,3) and not(r['tie'] and r['timeout']) and ((r['choice']>=0)==(not (r['tie'] or r['timeout'])))
    prior=checked(reg['history']);advance=checked(complete['advance']);history=checked(advance['actual_history'])
    assert history['records'][:-1]==prior['records'] and history['rounds'][:-1]==prior['rounds']
    for key in ('target_sha256','selected_head_sha256','registry_sha256','bridge_cost_ancestry','trust_radius'):assert history[key]==prior[key]
    reference=next(r for r in prior['records'] if r['repeat_ids']==[0] and not any(r['coordinates']))
    assert rows[0]==checked(reference['endpoints'])
    measured=history['records'][-1];assert measured['endpoints']['sha256']==bank['records'][1]['endpoints']['sha256']
    scores=[scalar.manual_score(target,part,lock['DT_offset_s']) for part in rows]
    scalar.compare_score(scores[0],checked(reference['score']));scalar.compare_score(scores[1],checked(measured['score']))
    deltas={g:scores[1]['metrics'][g]-scores[0]['metrics'][g] for g in GUARDS}
    for g,v in deltas.items():close(v,measured['guard_deltas'][g])
    passed=all(v<=1e-12 for v in deltas.values());assert measured['point_guard_noninferiority']==passed
    before=min(checked(x['score'])['objective']['J'] for x in prior['records'] if x['repeat_ids']==[0] and x['point_guard_noninferiority'])
    after=min(before,scores[1]['J']) if passed else before
    progress=after<before-1e-6
    assert history['rounds'][-1]['actual_five_guard_R1_progress']==progress
    expected_plateau=0 if progress else prior['plateau_rounds']+1
    assert prior['plateau_rounds']==2 and history['plateau_rounds']==expected_plateau
    for r in history['rounds'][:-1]:checked(r['cost_ledger'])
    report=dict(schema='independent_actual_W0_post_bottleneck_GP_R1_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),scalar_method=pin(IND/'review_actual_W0_jointLP02_intrinsic_R3_02.py'),completion_record=pin(RUN/'completion_record.json'),verified_bank=complete['native_bank'],history=advance['actual_history'],proposal=reg['expected_request'],rows=14324,images=720,people=20,records=[dict(role=role,J=s['J'],metrics=s['metrics']) for role,s in zip(('reference','actual_GP_candidate'),scores)],J_reduction_percent=100*(scores[0]['J']-scores[1]['J'])/scores[0]['J'],all_five_point_guards_passed=passed,guard_deltas=deltas,failed_guards=[g for g,v in deltas.items() if v>1e-12],both_HH_components_within_bounds=scores[1]['J']<=1,plateau_rounds=expected_plateau,all_402_files_rehashed=True,inventory_bytes=total,independent_proof_counts=dict(counts),native_device_seconds=seconds,authoritative_billed_wall_seconds=None,all_past_costs_preserved=True,raw_audit_reused_unchanged=True,no_new_fit=True,no_new_native_run=True,no_API=True,accepted=False,final_identity_locked=False,generated_R3_request_not_launched=advance['next_request'],next_decision='Required bottleneck review before any further native point or blind confirmation; lower J does not establish guard-qualified progress.')
    report.update(no_new_fits=True,registration=pin(registration),review_CPU_seconds=__import__('time').process_time()-CPU_START,review_wall_seconds=__import__('time').monotonic()-WALL_START)
    with target_path.open('x',encoding='utf8') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(review=pin(target_path),J_reduction_percent=report['J_reduction_percent'],records=report['records'],failed_guards=report['failed_guards'],plateau_rounds=expected_plateau)))
if __name__=='__main__':
    import argparse
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(REPO))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True);args=parser.parse_args()
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):main(args.registration)
