"""Fit registered ownTRAIN reporting maps on matched pilot R3, never held.

Reference calibration can start from the already verified cached R10 subset.
Candidate calibration requires independently verified native point paths.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_observation import own_pilot_rows,calibrate
from behavioral.research.pooled_protocol import read_rows
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.check_native_precision_metrics import frequencies
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json'
RUN='20261031t201300z-wang-bo-init-20261103t005211z'

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Registered immutable input changed')
    return read(b['path'])

def register():
    if REG.exists():raise FileExistsError('Preserve prospective calibration registration')
    g=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')
    names=('tools/fit_wang_bo_observers.py','behavioral/research/wang_bo_observation.py',
        'behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py',
        'behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py','tools/check_native_precision_metrics.py',
        'behavioral/research/human_native_comparison.py','tools/fit_pooled_observation.py')
    value=dict(schema='prospective_native_Wang_BO_ownTRAIN_reporting_score_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        source_sha256={n:sha(ROOT/n) for n in names},protocol=g['original_protocol'],tasks=g['tasks'],
        native_jobs=bind(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json'),
        reference_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'),
        anticipated_native_bank=str(ROOT.parent/'work/kaggle_parallel_vision'/RUN/'verified_01/comparison.json'),
        objective=g['objective'],primary_confidence='parametric',secondary_confidence='histogram',
        observer='Unchanged7parameter empirical reporting equation; TRAIN-moment sigmaD/sigmaM, two bounded L1 mean-time coefficients, three TRAIN-only bounded Powell confidence starts. Same geometry and support for candidate/reference.',
        primary_objective='(.5*(JSD/marginJSD+accuracyMAE/marginAcc)+.5*(DTmeanMAE/marginDT+RTmeanMAE/marginRT)+CmeanMAE/marginC)/3',
        reweighting='Only add constant-with-respect-to-observer accuracy term and rescale constant choice component; the separable mean-time and confidence optimizers are unchanged by this choice-component weighting.',
        pilot_scope='Only preselected12sources/class and all5noises, intersect original ownTRAIN. Preserve original full outerTRAIN signature separately from the pilot signature. Original full-TRAIN human-human margins unchanged.',
        native_sampling='Exactly actual repeats0/1/2 and paired physical slots for both candidate and cached reference; all proposed stimuli registered before new outcomes.',
        candidate_eligibility='Require independently verified complete task8point native coverage and point controls. Failed controls or nonconverged reporting fits get no GP scalar; actual choice paths remain preserved.',
        missing_support='Any missing observed DT/RT/C group prevents a valid GP objective; do not lower loss by omitting groups or fabricate responses.',
        per_fit_watchdog_seconds=dict(histogram=10.,parametric=120.),confidence_starts=3,confidence_max_nfev=2000,
        max_processes=2,threads_per_process=1,local_numerical_total_cap_seconds=None,
        reference_reuse='A later candidate run must reuse these byte-exact reference fits if source/protocol/support signatures match; do not repeat unchanged baseline calibration.',
        GP_history='Only common outcome-independent initial points or that context own proposals; never import another context outcome-dependent proposal coordinates/losses into this context selection history.',
        held_evaluation_requires_independent_TRAIN_seal=True,held_rows_used_for_fitting=False,
        allow_complete_task_from_partial_bank=True,raw_human_uploaded=False,new_SNN_or_connector_training=False,
        prior_local_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/Wang_added_value_reference_TRAIN_independent_01.json'),
        prior_GPU_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/account_costs_after_initial_failure_01.json'),
        save_reserve_bytes=512*1024**2,forecast_local_bytes=100*1024**2,human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value

def checked_inputs(reg,task,bank=None):
    protocol=checked_protocol(reg['protocol']['path']);bound(reg['protocol'])
    manifest=bound(reg['native_jobs']);jobs=[j for j in manifest['jobs'] if j['tasks']==[task]]
    if len(jobs)!=3 or len({tuple(j['native_plan']['coverage']['image_indices']) for j in jobs})!=1:raise ValueError('Exact registered task stimulus set required')
    ids=jobs[0]['native_plan']['coverage']['image_indices'];samples=None
    from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
    j=jobs[0];c=FrozenCaseEvidenceCapsule(Path(j['evidence_origin_manifest']).parent,j['evidence_capsule']['manifest_sha256'],task,j['expected_checkpoint_sha256'][task]);samples=c.samples['test_noisy']
    reference=bound(reg['reference_bank']);e=next(x for x in reference['jobs'] if x['task']==task)
    if reference['status']!='verified' or e['status']!='verified' or not e['readout_eligible'] or sha(e['endpoint_path'])!=e['endpoint_sha256']:raise ValueError('Verified eligible reference R10 required')
    native=[r for r in read_native(e['endpoint_path']) if r['repeat'] in (0,1,2) and r['index'] in ids]
    frequencies(native,ids,samples,int(task[0]),j['decision_readout'])
    arms={'reference':dict(rows=native,eligible=True,candidate=e['locked_candidate'],endpoint=bind(e['endpoint_path']))}
    if bank is not None:
        b=read(bank)
        if (b.get('schema')!='native_Wang_BO_initial_bank_v29' or b['jobs_manifest_sha256']!=reg['native_jobs']['sha256']
                or b.get('collector_sha256')!=sha(ROOT/'tools/collect_wang_bo_initial_v2.py')):raise ValueError('Independently collected exact point bank required')
        taskentries=[x for x in b['jobs'] if x['task']==task]
        points=[x for x in b['candidates'] if x['task']==task]
        if len(taskentries)!=3 or any(x['status']!='verified' for x in taskentries) or {x['candidate']['id'] for x in points}!={f'bo-init-{i:02d}' for i in range(8)}:raise ValueError('Full independently verified task coverage required')
        for x in points:
            if x['image_indices']!=ids or x['native_repeats_per_image']!=3 or sha(x['endpoint_path'])!=x['endpoint_sha256']:raise ValueError('Changed point/support/repetition identity')
            values=read_native(x['endpoint_path']);frequencies(values,ids,samples,int(task[0]),j['decision_readout'])
            arms[x['candidate']['id']]=dict(rows=values,eligible=x['readout_eligible'],candidate=x['candidate'],endpoint=bind(x['endpoint_path']))
    return protocol,ids,samples,arms

def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);out=Path(plan['output'])/task;out.mkdir();tick,cpu=time.monotonic(),time.process_time()
    result=dict(status='running',task=task,contexts=[],held_evaluation_performed=False,goal_complete=False)
    def progress(d):
        value=dict(d,task=task,wall_seconds=time.monotonic()-tick)
        write_json(out/'progress.json',value);print('WANG_BO_OBSERVER '+json.dumps(value),flush=True)
    try:
        for n,d in reg['source_sha256'].items():
            if sha(ROOT/n)!=d:raise ValueError('Registered fitter source changed')
        if plan.get('candidate_bank') and sha(plan['candidate_bank'])!=plan['candidate_bank_sha256']:raise ValueError('Verified candidate bank changed after plan lock')
        protocol,ids,samples,arms=checked_inputs(reg,task,plan.get('candidate_bank'))
        rows=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(rows)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in rows})!=20:raise ValueError('All original cohort observations required')
        source_ids={samples[i]['source_id'] for i in ids};k=int(task[0])
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for grouping in ('source','subject'):
                for fold in protocol['tasks'][task]['folds'][grouping]:
                    name=grouping+'_'+str(fold['fold']);train,proof=own_pilot_rows(rows,fold,grouping,source_ids)
                    entry=dict(name=name,grouping=grouping,fold=fold['fold'],TRAIN_proof=proof,models={},held_evaluation_performed=False)
                    for arm,info in arms.items():
                        if arm=='reference' and plan.get('reference_observers'):
                            prior=bound(plan['reference_observers']);r=next(x for x in prior['attempts'] if x['task']==task);old=bound(r['result']);oldctx=next(x for x in old['contexts'] if x['name']==name)
                            if oldctx['TRAIN_proof']!=proof:raise ValueError('Reference pilot support changed; never reuse mismatched fit')
                            entry['models'][arm]=dict(oldctx['models']['reference'],reused_exactly=True);continue
                        if not info['eligible']:
                            entry['models'][arm]=dict(status='ineligible_native_controls',v29_objective=None);continue
                        values=[v for v in info['rows'] if v['source_id'] in set(proof['source_ids'])]
                        def update(d):progress(dict(d,context=name,arm=arm,contexts_done=len(result['contexts'])))
                        update(dict(phase='starting_calibration'))
                        folder=out/name/arm
                        fitted=calibrate(train,values,k,fold,folder,limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=update)
                        entry['models'][arm]=dict(status=fitted['status'],TRAIN_result=bind(folder/'TRAIN_result.json'),v29_objective=fitted.get('v29_objective'),native_endpoint=info['endpoint'],candidate=info['candidate'])
                    result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        result['status']='TRAIN_attempts_terminal' if len(result['contexts'])==10 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick)
    write_json(out/'TRAIN_task.json',result);return result

def run(registration,output,bank=None,reference_observers=None,tasks=('3class','4class')):
    registration,output=map(lambda p:Path(p).resolve(),(registration,output))
    if output.exists():raise FileExistsError('Inspect an existing fitting attempt; never duplicate or reset it')
    reg=read(registration)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective fitting source changed')
    if bank is not None and reference_observers is None:raise ValueError('Reuse the original matched reference fits; do not recalibrate them')
    if bank is None and reference_observers is not None:raise ValueError('Reference-only fit cannot re-read itself')
    if shutil.disk_usage(ROOT.anchor).free<reg['save_reserve_bytes']+reg['forecast_local_bytes']:raise OSError('Preserved output/save reserve is insufficient')
    for task in tasks:checked_inputs(reg,task,bank)
    if reference_observers is not None:
        old=read(reference_observers)
        if old['registration']!=bind(registration):raise ValueError('Reference fitter geometry/source registration changed')
    output.mkdir();plan=dict(schema='native_Wang_BO_ownTRAIN_reporting_plan_v29',output=str(output),registration=bind(registration),
        candidate_bank=str(Path(bank).resolve()) if bank else None,candidate_bank_sha256=sha(bank) if bank else None,
        reference_observers=bind(reference_observers) if reference_observers else None,
        maximum_processes=2,threads_per_process=1,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    def one(task):
        start=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as stream:
            p=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=p.pid,status='running',script=__file__,task=task))
            # Observation timeout is not evidence of termination. Preserve PID
            # and leave the child untouched for authoritative revalidation.
            try:code=p.wait(timeout=3600*24)
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json';value=dict(task=task,pid=p.pid,returncode=code,worker_wall_seconds=time.monotonic()-start,status='terminal' if code is not None else 'watchdog_elapsed_liveness_unresolved',result=bind(path) if path.exists() else None,log=bind(log));write_json(output/(task+'_process.json'),value);return value
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,tasks))
    result=dict(schema='native_Wang_BO_ownTRAIN_reporting_ledger_v29',status='TRAIN_attempts_terminal' if all(a['returncode'] is not None for a in attempts) else 'unresolved_live_worker',registration=bind(registration),plan=bind(output/'plan.json'),attempts=attempts,
        prior_local_ledger=reg['prior_local_ledger'],prior_GPU_ledger=reg['prior_GPU_ledger'],all_prior_costs_retained=True,local_numerical_total_cap_seconds=None,
        independent_TRAIN_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));p.add_argument('--registration',type=Path,default=REG);p.add_argument('--output',type=Path);p.add_argument('--bank',type=Path);p.add_argument('--reference-observers',type=Path);p.add_argument('--tasks',nargs='+',choices=('3class','4class'),default=['3class','4class']);a=p.parse_args()
    r=register() if a.register else worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.output,a.bank,a.reference_observers,a.tasks)
    print(json.dumps({k:r[k] for k in ('schema','status','task','error') if k in r}))
