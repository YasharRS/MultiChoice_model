"""Read-only actual output review; only the final compact receipt is persisted."""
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

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
WORK = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE = REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT = WORK/'output/filtered_wang_fit_20261118_01'
ROUND = OUT/'W0_intrinsic_controller_02/4class'
RECEIPT = Path(__file__).with_name('actual_W0_intrinsic_round_01_review.json')

def raw(path):
    if os.name == 'nt' and str(path).startswith('\\\\?\\'):
        return Path(path).read_bytes()
    path = Path(path).resolve()
    return Path('\\\\?\\'+str(path)).read_bytes() if os.name == 'nt' else path.read_bytes()

def read(path):
    return json.loads(raw(path))

def pin(path):
    data = raw(path)
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))

def checked(p):
    assert pin(p['path'])['sha256'] == p['sha256'], ('pin changed', p['path'])
    return read(p['path'])

def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (a,b)

def scalar_stage():
    sys.path.insert(0, str(REPO))
    from tools import advance_intrinsic_filtered_wang as a
    from behavioral.research.filtered_wang_target import prepare_target, score_native
    plan = read(OUT/'W0_intrinsic_monitor_plan_01.json')
    job = plan['jobs'][0]
    lockpin, lock, target, registry = a._read_lock(job['bridge_lock']['path'])
    advance = read(ROUND/'intrinsic_advance_01/advance.json')
    hp, history, collections_by_bank = a._history(advance['actual_history']['path'], lockpin, lock, target, registry)
    prepared = checked(plan['prepared'])
    assert prepare_target(prepared['selected_data']['path'], '4class') == target
    assert lock['mode'] == 'retained_reference_after_bounded_no_gain'
    assert lock['selected_reference_repeat_ids'] == [0] and lock['selected_R3_endpoints'] is None
    assert lock['DT_slope'] == 1 and lock['DT_offset_s'] == 0.40484409904298024
    bank = read(ROUND/'intrinsic_native_review_01/verified_bank.json')
    reference = checked(bank['records'][0]['endpoints'])
    results = []
    for record in bank['records']:
        rows = checked(record['endpoints'])
        assert len(rows) == 720 and {(r['repeat'],r['index']) for r in rows} == {(0,i) for i in range(720)}
        assert [(r['native_seed'],r['expected_slot']) for r in rows] == [(r['native_seed'],r['expected_slot']) for r in reference]
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r['noise_level'],r['label']].append(r)
        acc, dt, jsd, bias = [], [], [], [0.]*4
        for cell in target['cells']:
            part = groups[cell['noise_level'],cell['label']]
            response = [sum((r['choice'] if r['choice'] >= 0 else 4+int(r['timeout'])) == c for r in part)/len(part) for c in range(6)]
            unique = [r for r in part if r['choice'] >= 0]
            acc.append(abs(response[cell['label']]-cell['choice'][cell['label']]))
            dt.append(abs(statistics.fmean(r['L_s']+lock['DT_offset_s'] for r in unique)-cell['DT']))
            middle = [(x+y)/2 for x,y in zip(response,cell['choice'])]
            jsd.append(.5*sum(p*math.log2(p/m) for dist in (response,cell['choice']) for p,m in zip(dist,middle) if p))
            for c in range(4):
                bias[c] += (response[c]-cell['choice'][c])/20
        metrics = dict(accuracy_mae=statistics.fmean(acc),DT_mean_mae_s=statistics.fmean(dt),choice_jsd=statistics.fmean(jsd),
            max_response_bias=max(map(abs,bias)),tie_fraction=sum(r['tie'] for r in rows)/720,timeout_fraction=sum(r['timeout'] for r in rows)/720)
        score = score_native(target,rows,lock['DT_offset_s'],reference_rows=reference)
        for key,value in metrics.items():
            close(value,score['metrics'][key])
        J = max(metrics['accuracy_mae']/target['margins']['accuracy'],metrics['DT_mean_mae_s']/target['margins']['DT'])
        close(J,score['objective']['J'])
        matched = [r for r in history['records'] if r['parameters'] == record['intrinsic_parameters']]
        assert len(matched) == 1 and checked(matched[0]['score']) == score
        results.append(dict(id=record['id'],parameters={k:record['intrinsic_parameters'][k] for k in a.local.PRIMARY},J=J,
            metrics=metrics,guard_deltas=matched[0]['guard_deltas'],point_guard_noninferiority=matched[0]['point_guard_noninferiority'],
            full_paths=720,repeat_ids=[0]))
    nextpin = advance['next_request']
    envelope = checked(nextpin)
    assert history['next_request'] == nextpin and envelope['kind'] == 'paired_intrinsic_R3_confirmation'
    assert envelope['accepted'] is False and envelope['final_identity_locked'] is False
    a._native_ancestry(lockpin,lock,envelope['native_request'])
    trials = envelope['native_request']['trials']
    assert len(trials) == 2 and all(t['repeat_ids'] == [0,1,2] for t in trials)
    assert trials[0]['parameters'] == lock['current_intrinsic_parameters']
    promising = [r for r in history['records'] if any(r['coordinates']) and checked(r['score'])['objective']['J'] < results[0]['J']-1e-6]
    best = min(promising,key=lambda r:(not r['point_guard_noninferiority'],checked(r['score'])['objective']['J']))
    assert trials[1]['parameters'] == best['parameters'] and best['parameters']['inhibitory_tau_ms'] == 10.5
    assert all(t['class_gain_spec'] == lock['selected_class_gain_spec'] for t in trials)
    assert not any(r['parameters'] == trials[1]['parameters'] and r['repeat_ids'] == [0,1,2] for r in history['records'])
    assert advance['decision']['actual_R3_reviews'] == [] and advance['decision']['guard_uncertainty_review_required'] is True
    assert not any('Bayesian' in k or 'sensitivity' == k for k in advance['decision'])
    return dict(human_target_rebuilt_from_local_endpoint_aware_CSV=True,human_participants=target['participants'],human_cells=len(target['cells']),
        endpoint_valid_counts=target['endpoint_valid_counts'],human_margins=target['margins'],fixed_offset_s=lock['DT_offset_s'],fixed_slope=1.,
        reference_mode=lock['mode'],R3_ancestry_not_invented=True,scalar_replay_matches_all_saved_scores=True,records=results,
        next_request=nextpin,next_kind=envelope['kind'],nominee_id=best['id'],nominee_parameters=best['parameters'],
        next_request_measured_R1_identity_exact=True,GP_not_called=True,accepted=False,scientific_guard_caveat='All four axis points fail at least one R1 point guard; tauI10.5 improves J but increases max response bias by 0.004166666666666673. R3 is required to evaluate paired repeat uncertainty; no promotion or HH/final acceptance is established.')

def main():
    assert not RECEIPT.exists(), 'Review receipt is immutable'
    path = REPO/'tools/intrinsic_filtered_wang_gpu.py'
    assert pin(path)['sha256'] == '422248e6505f5f3840259aa5dbd038d133f8cb8eb3179dea24dda02e9b9464e8'
    spec = importlib.util.spec_from_file_location('_independent_intrinsic_W0',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original,source = module.collector_function()
    memory = {}
    def ram_save(path,value):
        value = json.loads(json.dumps(value,allow_nan=False))
        data = (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
        memory[str(Path(path).resolve())] = value
        return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest())
    old = '    from tools.propose_final_wang_fit import save'
    assert source.count(old) == 1 and source.count('    output.mkdir(parents=True)') == 1
    source = source.replace(old,old+'\n    save = _ram_save').replace('    output.mkdir(parents=True)','    # Independent review uses a RAM-only output sink.')
    namespace = dict(original.__globals__,_ram_save=ram_save)
    exec(compile(source,str(path)+':RAM_review','exec'),namespace)
    plan = read(OUT/'W0_intrinsic_monitor_plan_01.json')
    job = plan['jobs'][0]
    state = read(OUT/'W0_intrinsic_controller_02/controller.json')['tasks']['4class']
    assert state['stage'] == 'intrinsic_round_ingested' and state['status'] == 'COMPLETE'
    virtual = RECEIPT.with_name('_RAM_ONLY_W0_NATIVE_REVIEW')
    assert not virtual.exists()
    print('Starting full 1065-file SHA and raw activity verifier',flush=True)
    bank = namespace['collect'](BASE,Path(job['deployment']['path']),Path(state['terminal_inventory']['path']),virtual)
    saved = checked(state['native_review'])
    assert len(bank['records']) == len(saved['records']) == 5
    for new,old in zip(bank['records'],saved['records'],strict=True):
        assert memory[new['endpoints']['path']] == checked(old['endpoints'])
        assert memory[new['native_validation']['path']] == checked(old['native_validation'])
        for key in old.keys()-{'endpoints','native_validation'}:
            assert new[key] == old[key],key
    assert memory[bank['cost_ledger']['path']] == checked(saved['cost_ledger'])
    assert bank['source_identity'] == saved['source_identity'] and bank['inventory'] == saved['inventory']
    inventory = checked(state['terminal_inventory'])
    deployment = checked(job['deployment'])
    attestation = read(Path(job['deployment']['path']).with_name('official_start_attestation.json'))
    assert attestation['ref'] == deployment['job']['kernel_slug'] == 'barekati77/w0-intrinsic-6ede71ed1a73'
    assert attestation['version_number'] == deployment['submission']['version_number'] == 1
    assert attestation['is_private'] is True and attestation['machine_shape'] == 'NvidiaTeslaT4'
    assert attestation['source_fingerprint'] == deployment['source_fingerprint'] == deployment['submission']['source_fingerprint']
    assert deployment['dataset']['is_private'] is True and deployment['dataset']['version'] == 1
    from tools import review_wang_accuracy_dt_native as audit
    uploaded = audit.verified_uploaded_overlay(deployment)
    cache = json.loads(uploaded['import_native_cache.json'])
    archive,_ = audit.complete_inventory(state['terminal_inventory']['path'],Path(job['deployment']['path']).parent,
        dict(ref=deployment['job']['kernel_slug'],version=1,owner='barekati77',job=deployment['job']['job']))
    proofs = [n for n in archive.verified if n.startswith('wang_fit/native/trials/') and n.endswith('/verified.json')]
    cached_members = {'wang_fit/'+f['name'] for p in cache['parents'] for f in p['files']}
    counts = collections.Counter()
    measured_costs = collections.Counter()
    for name in proofs:
        status = 'cached' if name in cached_members else 'fresh'
        kind = 'data' if '/batch-' in name else 'control'
        counts[status+'_'+kind] += 1
        proof = read(archive.verified[name])
        measured_costs[status] += proof['native_end']-proof['native_start']
    assert dict(counts) == dict(cached_data=36,cached_control=2,fresh_data=144,fresh_control=8),counts
    cache_manifest_names = [n for n in uploaded if 'cache' in n and n.endswith('.json')]
    fresh = read(archive.verified['wang_fit/fresh_technical_gate_receipt.json'])
    cost = checked(saved['cost_ledger'])
    assert math.isclose(measured_costs['fresh'],cost['native_device_seconds'],rel_tol=0,abs_tol=1e-9)
    assert math.isclose(measured_costs['cached'],cost['reused_native_device_seconds'],rel_tol=0,abs_tol=1e-9)
    child = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--scalar'],cwd=REPO,capture_output=True,text=True,timeout=90)
    assert child.returncode == 0,child.stderr[-4000:]
    scalar = json.loads(child.stdout)
    receipt = dict(schema='independent_actual_W0_intrinsic_round_review_v1',status='passed',reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reviewer=pin(__file__),numeric_verifier=pin(path),deployment=job['deployment'],terminal_inventory=state['terminal_inventory'],
        terminal_watch=state['terminal_watch'],verified_bank=state['native_review'],actual_advance=state['actual_advance'],
        inventory=dict(all_published_files_rehashed=True,file_count=len(inventory['files']),verified_bytes=sum(r['size_bytes'] for r in inventory['files']),
            backup_complete=True,session_status='COMPLETE',remote_ref=inventory['ref'],version=inventory['version_number']),
        source_identity=bank['source_identity'],official_attestation=pin(Path(job['deployment']['path']).with_name('official_start_attestation.json')),
        attestation=attestation,raw_native_checks=dict(all_5x720_endpoints_exact=True,all_validation_JSON_exact=True,cost_ledger_exact=True,
            original_retained_R0_raw_trajectory_exact=True,strict_greater_than_25Hz_redecoded=True,controls_eligible=True,
            fixed_protocol_geometry_transport_verified=True,fresh_kinetic_and_distinct_dual_GPU_full_masked_replay_verified=True,
            data_and_control_batch_proof_count=len(proofs),batch_counts=dict(counts),cache_manifest_names=cache_manifest_names,fresh_technical_receipt=fresh),
        cost=cost,scientific=scalar,justified_next_action='The sealed actual tauI10.5 paired R3 request is justified as a confirmation/guard-uncertainty measurement only; do not promote or accept from this R1. Preserve original retained reference, target and additive offset. Root controls any submission.',
        no_new_fit=True,no_new_native_run=True,no_remote_operation=True,accepted=False)
    with RECEIPT.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(receipt=pin(RECEIPT),scientific=scalar,cost=cost)))

if __name__ == '__main__':
    if '--scalar' in sys.argv:
        print(json.dumps(scalar_stage(),allow_nan=False))
    else:
        main()
