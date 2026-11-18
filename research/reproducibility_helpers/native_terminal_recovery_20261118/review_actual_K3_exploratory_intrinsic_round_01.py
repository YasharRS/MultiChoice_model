"""Independent actual K3 review, with a RAM-only raw-verifier output sink."""
import collections
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from review_actual_W0_intrinsic_round_01 import raw,read,pin,checked,close
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
ROUND=OUT/'K3_exploratory_controller_01/3class'
RECEIPT=Path(__file__).with_name('actual_K3_exploratory_intrinsic_round_01_review.json')

def manual_score(target,rows,offset):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['noise_level'],r['label']].append(r)
    acc,dt,jsd,bias=[],[],[],[0.]*3
    for cell in target['cells']:
        part=groups[cell['noise_level'],cell['label']]
        response=[sum((r['choice'] if r['choice']>=0 else 3+int(r['timeout']))==c for r in part)/len(part) for c in range(5)]
        unique=[r for r in part if r['choice']>=0]
        acc.append(abs(response[cell['label']]-cell['choice'][cell['label']]))
        dt.append(abs(statistics.fmean(r['L_s']+offset for r in unique)-cell['DT']))
        middle=[(x+y)/2 for x,y in zip(response,cell['choice'])]
        jsd.append(.5*sum(p*math.log2(p/m) for dist in (response,cell['choice']) for p,m in zip(dist,middle) if p))
        for c in range(3):
            bias[c]+=(response[c]-cell['choice'][c])/15
    metrics=dict(accuracy_mae=statistics.fmean(acc),DT_mean_mae_s=statistics.fmean(dt),choice_jsd=statistics.fmean(jsd),
        max_response_bias=max(map(abs,bias)),tie_fraction=sum(r['tie'] for r in rows)/len(rows),timeout_fraction=sum(r['timeout'] for r in rows)/len(rows))
    return dict(metrics=metrics,J=max(metrics['accuracy_mae']/target['margins']['accuracy'],metrics['DT_mean_mae_s']/target['margins']['DT']))

def scalar_stage():
    sys.path.insert(0,str(REPO))
    from tools import exploratory_intrinsic_wang as a
    from behavioral.research.filtered_wang_target import prepare_target,score_native
    plan=read(OUT/'K3_exploratory_monitor_plan_01.json')
    rp,reference,target,registry=a._read_lock(plan['jobs'][0]['working_reference']['path'])
    advance=read(ROUND/'intrinsic_advance_01/advance.json')
    hp,history,collections_by_bank=a._history(advance['actual_history']['path'],rp,reference,target,registry)
    prepared=checked(plan['prepared'])
    assert prepare_target(prepared['selected_data']['path'],'3class')==target
    assert reference['mode']=='exploratory_verified_R3_fixed_head' and reference['head_noninferiority_qualified'] is False
    assert reference['admitted_for_exploration_only'] is True and reference['accepted'] is False
    assert reference['DT_offset_s']==0.59814051609296 and reference['DT_slope']==1.
    assert checked(reference['old_failed_qualification'])['paired_uncertainty_review_passed'] is False
    original=[r for r in checked(reference['original_R3_endpoints']) if r['repeat']==0]
    working=checked(reference['working_R0_endpoints'])
    originals=manual_score(target,original,reference['DT_offset_s'])
    workings=manual_score(target,working,reference['DT_offset_s'])
    bank=read(ROUND/'intrinsic_native_review_01/verified_bank.json')
    results=[]
    for record in bank['records']:
        rows=checked(record['endpoints'])
        assert len(rows)==540 and {(r['repeat'],r['index']) for r in rows}=={(0,i) for i in range(540)}
        assert [(r['native_seed'],r['expected_slot']) for r in rows]==[(r['native_seed'],r['expected_slot']) for r in working]
        score=score_native(target,rows,reference['DT_offset_s'],reference_rows=working)
        scalar=manual_score(target,rows,reference['DT_offset_s'])
        close(scalar['J'],score['objective']['J'])
        for key,value in scalar['metrics'].items():
            close(value,score['metrics'][key])
        matched=[r for r in history['records'] if r['parameters']==record['intrinsic_parameters']]
        assert len(matched)==1 and checked(matched[0]['score'])==score
        report=a.comparison_report(target,rows,reference)
        assert matched[0]['dual_reference_comparison']==report
        dual={}
        for key,base in (('original_t11_theta0',originals),('working_head_theta0',workings)):
            comparison=report['comparisons'][key]
            close(comparison['J_delta'],scalar['J']-base['J'])
            for name,value in comparison['guard_deltas'].items():
                close(value,scalar['metrics'][name]-base['metrics'][name])
            dual[key]=dict(J_delta=comparison['J_delta'],guard_deltas=comparison['guard_deltas'])
        results.append(dict(id=record['id'],parameters={k:record['intrinsic_parameters'][k] for k in a.local.PRIMARY},
            J=scalar['J'],metrics=scalar['metrics'],dual_reference=dual,point_guard_noninferiority=matched[0]['point_guard_noninferiority'],
            all_five_point_guards_nonworse_against_both=report['all_five_point_guards_nonworse_against_both'],full_paths=540,repeat_ids=[0]))
    envelope=checked(advance['next_request'])
    assert history['next_request']==advance['next_request'] and envelope['kind']=='paired_intrinsic_R3_confirmation'
    assert envelope['accepted'] is False and envelope['head_noninferiority_qualified'] is False and envelope['admitted_for_exploration_only'] is True
    a._native_ancestry(rp,reference,envelope['native_request'])
    trials=envelope['native_request']['trials']
    assert len(trials)==2 and all(t['repeat_ids']==[0,1,2] for t in trials)
    assert trials[0]['parameters']==reference['current_intrinsic_parameters']
    promising=[r for r in history['records'] if any(r['coordinates']) and checked(r['score'])['objective']['J']<workings['J']-1e-6]
    best=min(promising,key=lambda r:(not r['point_guard_noninferiority'],checked(r['score'])['objective']['J']))
    assert trials[1]['parameters']==best['parameters'] and best['parameters']['inhibition_scale']==1.05
    assert all(t['class_gain_spec']==reference['working_class_gain_spec'] for t in trials)
    assert not any(r['parameters']==trials[1]['parameters'] and r['repeat_ids']==[0,1,2] for r in history['records'])
    assert advance['decision']['actual_R3_reviews']==[] and advance['decision']['guard_uncertainty_review_required'] is False
    assert 'Bayesian_diagnostics' not in advance['decision'] and 'sensitivity' not in advance['decision']
    return dict(human_target_rebuilt_from_local_endpoint_aware_CSV=True,human_participants=target['participants'],human_cells=len(target['cells']),
        endpoint_valid_counts=target['endpoint_valid_counts'],human_margins=target['margins'],fixed_offset_s=reference['DT_offset_s'],fixed_slope=1.,
        original_reference=originals,working_reference=workings,head_noninferiority_qualified=False,mode=reference['mode'],
        old_failed_qualification=reference['old_failed_qualification'],exploratory_registration=reference['exploratory_registration'],
        all_saved_scalar_scores_and_dual_reference_reports_reproduced=True,records=results,next_request=advance['next_request'],
        next_kind=envelope['kind'],nominee_id=best['id'],nominee_parameters=best['parameters'],next_request_measured_R1_identity_exact=True,
        GP_not_called=True,accepted=False,scientific_caveat='The inhibition1.05 R1 point improves J and all five point guards versus BOTH original and working R0. This is a single paired repeat, not uncertainty-qualified R3 or HH/R10 acceptance. The original failed head uncertainty screen remains failed and the branch remains explicitly exploratory.')

def main():
    assert not RECEIPT.exists(),'Review receipt is immutable'
    path=REPO/'tools/exploratory_filtered_wang_gpu.py'
    assert pin(path)['sha256']=='f0259ef1fa32938b48b77e42b6b39e83982055a2345e17bb993f559cb16c848d'
    spec=importlib.util.spec_from_file_location('_independent_exploratory_K3',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original,source=module.collector_function()
    memory={}
    def ram_save(path,value):
        value=json.loads(json.dumps(value,allow_nan=False))
        data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
        memory[str(Path(path).resolve())]=value
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest())
    old='    from tools.propose_final_wang_fit import save'
    assert source.count(old)==1 and source.count('    output.mkdir(parents=True)')==1
    source=source.replace(old,old+'\n    save = _ram_save').replace('    output.mkdir(parents=True)','    # Independent RAM-only output sink.')
    namespace=dict(original.__globals__,_ram_save=ram_save)
    exec(compile(source,str(path)+':RAM_review','exec'),namespace)
    plan=read(OUT/'K3_exploratory_monitor_plan_01.json')
    job=plan['jobs'][0]
    state=read(OUT/'K3_exploratory_controller_01/controller.json')['tasks']['3class']
    assert state['stage']=='intrinsic_round_ingested' and state['status']=='COMPLETE'
    virtual=RECEIPT.with_name('_RAM_ONLY_K3_NATIVE_REVIEW')
    assert not virtual.exists()
    print('Starting full983-file SHA and raw activity verifier',flush=True)
    bank=namespace['collect'](BASE,Path(job['deployment']['path']),Path(state['terminal_inventory']['path']),virtual)
    saved=checked(state['native_review'])
    assert len(bank['records'])==len(saved['records'])==5
    for new,old in zip(bank['records'],saved['records'],strict=True):
        assert memory[new['endpoints']['path']]==checked(old['endpoints'])
        assert memory[new['native_validation']['path']]==checked(old['native_validation'])
        for key in old.keys()-{'endpoints','native_validation'}:
            assert new[key]==old[key],key
    assert memory[bank['cost_ledger']['path']]==checked(saved['cost_ledger'])
    assert bank['source_identity']==saved['source_identity'] and bank['inventory']==saved['inventory']
    inventory=checked(state['terminal_inventory']);deployment=checked(job['deployment'])
    attestation=read(Path(job['deployment']['path']).with_name('official_start_attestation.json'))
    assert attestation['ref']==deployment['job']['kernel_slug']=='hmohammadi03/t11-explore-primary-2582e230d157'
    assert attestation['version_number']==deployment['submission']['version_number']==1
    assert attestation['is_private'] is True and attestation['machine_shape']=='NvidiaTeslaT4'
    assert attestation['source_fingerprint']==deployment['source_fingerprint']==deployment['submission']['source_fingerprint']
    assert deployment['dataset']['is_private'] is True and deployment['dataset']['version']==1
    from tools import review_wang_accuracy_dt_native as audit
    uploaded=audit.verified_uploaded_overlay(deployment)
    cache=json.loads(uploaded['import_native_cache.json'])
    archive,_=audit.complete_inventory(state['terminal_inventory']['path'],Path(job['deployment']['path']).parent,
        dict(ref=deployment['job']['kernel_slug'],version=1,owner='hmohammadi03',job=deployment['job']['job']))
    cached={'wang_fit/'+f['name'] for p in cache['parents'] for f in p['files']}
    counts=collections.Counter();measured_costs=collections.Counter()
    proofs=[n for n in archive.verified if n.startswith('wang_fit/native/trials/') and n.endswith('/verified.json')]
    for name in proofs:
        status='cached' if name in cached else 'fresh'
        kind='data' if '/batch-' in name else 'control'
        counts[status+'_'+kind]+=1
        proof=read(archive.verified[name]);measured_costs[status]+=proof['native_end']-proof['native_start']
    assert dict(counts)==dict(cached_data=27,cached_control=2,fresh_data=108,fresh_control=8),counts
    cost=checked(saved['cost_ledger'])
    assert math.isclose(measured_costs['fresh'],cost['native_device_seconds'],rel_tol=0,abs_tol=1e-9)
    assert math.isclose(measured_costs['cached'],cost['reused_native_device_seconds'],rel_tol=0,abs_tol=1e-9)
    fresh=read(archive.verified['wang_fit/fresh_technical_gate_receipt.json'])
    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--scalar'],cwd=REPO,capture_output=True,text=True,timeout=90)
    assert child.returncode==0,child.stderr[-4000:]
    scalar=json.loads(child.stdout)
    review=dict(schema='independent_actual_K3_exploratory_intrinsic_round_review_v1',status='passed',
        reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reviewer=pin(__file__),pin_reader=pin(Path(__file__).with_name('review_actual_W0_intrinsic_round_01.py')),
        numeric_verifier=pin(path),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],terminal_watch=state['terminal_watch'],
        verified_bank=state['native_review'],actual_advance=state['actual_advance'],
        inventory=dict(all_published_files_rehashed=True,file_count=len(inventory['files']),verified_bytes=sum(r['size_bytes'] for r in inventory['files']),
            backup_complete=True,session_status='COMPLETE',remote_ref=inventory['ref'],version=1),source_identity=bank['source_identity'],
        official_attestation=pin(Path(job['deployment']['path']).with_name('official_start_attestation.json')),attestation=attestation,
        raw_native_checks=dict(all_5x540_endpoints_exact=True,all_validation_JSON_exact=True,cost_ledger_exact=True,
            working_R0_raw_trajectory_exact_to_actual_class_R3=True,strict_greater_than_25Hz_redecoded=True,controls_eligible=True,
            fixed_protocol_geometry_and_parameter_transport_verified=True,fresh_kinetic_and_distinct_dualGPU_full_masked_replay_verified=True,
            data_and_control_proof_count=len(proofs),batch_counts=dict(counts),fresh_technical_receipt=fresh),cost=cost,scientific=scalar,
        justified_next_action='The exact inhibition1.05 point is justified for paired R3 confirmation with fixed working head and BOTH original/working promotion guards. Preserve unqualified starting-head status. R1 is not acceptance; no HH/final-R10/no-image completion is established.',
        no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(review,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=scalar,cost=cost)))

if __name__=='__main__':
    if '--scalar' in sys.argv:
        print(json.dumps(scalar_stage(),allow_nan=False))
    else:
        main()
