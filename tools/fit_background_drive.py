"""One bounded native-parameter selection using frozen ownTRAIN report maps.

No report-layer optimizer, held human scoring, notebook submission or retry is
available here. Independent native validation and original target preparation
precede a single charged8s cold worker per task. Raw human rows stay local and
are not passed to the numerical worker; cached ownTRAIN sufficient statistics
are independently replayed on the original rows in the separate reviewer.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.background_drive_fit import select,REFERENCE
from behavioral.research.background_drive_plan import input_setting,SETTINGS
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261101'
CACHE=BASE/'background_drive_TRAIN_cache_01/manifest.json'
PARENT=ROOT/'research/BACKGROUND_DRIVE_CONTROL_20261102.json'
FIELDS=('index','source_id','label','noise_level','repeat','slot','native_seed','choice','tie','timeout','L_s','gap_hz','setting')
SOURCE_FILES=('tools/fit_background_drive.py','tools/review_background_drive.py','behavioral/research/background_drive_fit.py',
    'behavioral/research/background_drive_plan.py','behavioral/research/pooled_observation.py','behavioral/pilot/observation.py',
    'tools/collect_background_drive.py','behavioral/research/background_drive_validation.py')


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]


def checked_inputs(bank_path):
    bank_path=Path(bank_path).resolve();bank=read(bank_path);cache=read(CACHE)
    if (bank.get('schema')!='background_drive_noisy_R1_bank_v1' or bank.get('status')!='verified'
            or len(bank.get('jobs',[]))!=2 or any(j['status']!='verified' for j in bank['jobs'])
            or bank['collector_sha256']!=sha(ROOT/'tools/collect_background_drive.py')
            or bank['parallel_verifier_sha256']!=sha(ROOT/'behavioral/research/background_drive_validation.py')):
        raise ValueError('Both independently verified full-native jobs required')
    terminal=ROOT.parent/'work/kaggle_parallel_vision'/bank['run_id']/'terminal_deployment_01.json'
    if sha(terminal)!=bank['deployment_sha256'] or sha(bank['jobs_manifest'])!=bank['jobs_manifest_sha256']:
        raise ValueError('Frozen exact-v1 native identity changed')
    if cache['status']!='prepared_original_TRAIN_summaries_only' or cache['model_selection_performed'] or cache['held_outcomes_scored']:
        raise ValueError('Unmodified original ownTRAIN summaries required')
    for name,digest in cache['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('OwnTRAIN summary interpretation changed: '+name)
    if sha(cache['protocol']['path'])!=cache['protocol']['sha256']:raise ValueError('Original protocol changed')
    protocol=read(cache['protocol']['path'])
    if bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']:raise ValueError('Cohort changed')
    native={};prepared={}
    for task in ('3class','4class'):
        spec=cache['tasks'][task]
        if sha(spec['path'])!=spec['sha256']:raise ValueError('OwnTRAIN cache changed')
        current=read(spec['path']);prepared[task]=current;baseline=current['reference_native'];expected=current['native_reference_identity']
        if len(current['contexts'])!=10 or current['held_outcomes_included']:raise ValueError('Exactly the original ten ownTRAIN contexts required')
        for c in current['contexts']:
            fold=next(f for f in protocol['tasks'][task]['folds'][c['grouping']] if f['fold']==c['fold'])
            if c['train_signature']!=fold['train_signature'] or c['held_outcomes_included']:raise ValueError('Foreign TRAIN target')
            source=c['reference_case']
            if sha(source['path'])!=source['sha256'] or read(source['path'])['calibrations']!=c['reference_calibrations']:
                raise ValueError('Previously fitted report mapping changed or was refitted')
        native[task]={REFERENCE:dict(rows=baseline,readout_eligible=current['reference_readout_eligible'])}
        index={r['index']:r for r in baseline};known={input_setting(expected,s)['id']:input_setting(expected,s) for s in SETTINGS}
        for entry in bank['candidates']:
            if entry['task']!=task:continue
            name=entry['candidate']['id']
            if entry['candidate']!=known.get(name) or name in native[task] or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
                raise ValueError('Unregistered, duplicated or changed native parameter point')
            rows=read_rows(entry['endpoint_path'])
            if len(rows)!=180*int(task[0]) or {r['index'] for r in rows}!=set(index):raise ValueError('All actual noisy stimuli required once')
            for row in rows:
                old=index[row['index']]
                if (row['setting']!=entry['candidate'] or any(row[n]!=old[n] for n in ('source_id','label','noise_level','repeat','slot','native_seed'))
                        or row['repeat']!=0):raise ValueError('Frozen input/native stream pairing changed')
            native[task][name]=dict(rows=[{n:r[n] for n in FIELDS} for r in rows],readout_eligible=entry['readout_eligible'])
        if set(native[task])!={REFERENCE,*known}:raise ValueError('Both registered native points required')
    return protocol,bank,prepared,native


def worker(plan_path,task):
    plan=read(plan_path);tick=time.monotonic();end=tick+plan['worker_seconds']-1.
    folder=Path(plan['output'])/task;folder.mkdir()
    result=dict(schema='ownTRAIN_background_native_parameter_task_v1',task=task,status='starting',contexts=[],
        held_outcomes_evaluated=False,new_observer_fits=0,goal_complete=False)
    def progress(value):
        value=dict(value,task=task,elapsed_seconds=time.monotonic()-tick,remaining_seconds=max(0,end-time.monotonic()))
        write_json(folder/'progress.json',value);print('BACKGROUND_PARAMETER_FIT '+json.dumps(value),flush=True)
    try:
        for name,digest in plan['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Bound selection source changed')
        for name in ('registration','native_cache','target_cache'):
            file=plan[name][task] if isinstance(plan[name],dict) and task in plan[name] else plan[name]
            if sha(file['path'])!=file['sha256']:raise ValueError('Bound selection input changed: '+name)
        data=read(plan['target_cache'][task]['path']);native=read(plan['native_cache'][task]['path'])
        if (data.get('task')!=task or len(data.get('contexts',[]))!=10
                or {(c['grouping'],c['fold']) for c in data['contexts']}!={(g,f) for g in ('source','subject') for f in range(5)}
                or data.get('held_outcomes_included') is not False or set(native)!={'unchanged','bg0975','bg1025'}):
            raise ValueError('Only all ten original ownTRAIN contexts and the exact three native settings are allowed')
        for context in data['contexts']:
            if time.monotonic()>=end:raise TimeoutError('Original local selection wall allowance exhausted')
            progress(dict(stage='ownTRAIN_native_coefficient',grouping=context['grouping'],fold=context['fold']))
            selected=select(context,native,int(task[0]))
            result['contexts'].append(dict(grouping=context['grouping'],fold=context['fold'],train_signature=context['train_signature'],
                reference_case=context['reference_case'],selection=selected,held_outcomes_used=False))
            write_json(folder/'result.json',result)
        result['status']='ownTRAIN_native_parameter_selection_locked'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds']=time.monotonic()-tick;write_json(folder/'result.json',result)
    progress(dict(stage='terminal',status=result['status'],contexts=len(result['contexts'])));return result


def run(bank_path,output,registration_path):
    bank_path,output,registration_path=map(lambda p:Path(p).resolve(),(bank_path,output,registration_path))
    if output.exists():raise FileExistsError('One selection attempt only; preserve every failed/incomplete result')
    registration=read(registration_path)
    if (registration['schema']!='registered_background_native_selection_v1' or registration['native_bank']['sha256']!=sha(bank_path)
            or registration['worker_seconds']!=8. or registration['new_observation_fits']!=0):raise ValueError('Source-bound one-attempt local registration required')
    protocol,bank,targets,native=checked_inputs(bank_path)
    prior_path=Path(registration['budget_source']['path']);prior=read(prior_path)
    if sha(prior_path)!=registration['budget_source']['sha256'] or prior['status']!='complete':raise ValueError('Latest carried allowance required')
    remaining=prior['retained_local_fit_seconds']
    if any(v<8.+35. for v in remaining.values()):raise ValueError('Preserve the original final calibration reserve')
    claim=ROOT.parent/'work/pooled_fit_budget_claims'/(sha(prior_path)+'.json');claim.parent.mkdir(exist_ok=True)
    with claim.open('x',encoding='utf-8') as stream:json.dump(dict(status='claimed',output=str(output)),stream)
    output.mkdir(parents=True);native_cache={}
    for task in native:
        p=output/(task+'_native_cache.json');write_json(p,native[task]);native_cache[task]=dict(path=str(p),sha256=sha(p))
    plan=dict(schema='bounded_background_native_selection_plan_v1',output=str(output),worker_seconds=8.,
        maximum_processes=2,threads_per_process=1,source_sha256=registration['source_files'],
        registration=dict(path=str(registration_path),sha256=sha(registration_path)),native_bank=dict(path=str(bank_path),sha256=sha(bank_path)),
        target_cache=read(CACHE)['tasks'],native_cache=native_cache,retained_before=remaining,
        budget_source=registration['budget_source'],final_reserve_seconds_per_task=35.,no_automatic_retry=True)
    write_json(output/'plan.json',plan)
    def one(task):
        tick=time.monotonic();log=output/(task+'.log');error=None
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.Popen([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--worker',str(output/'plan.json'),'--task',task],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            try:code=process.wait(timeout=8.)
            except subprocess.TimeoutExpired:
                process.kill();process.wait();code=124;error='Hard8s cold worker wall limit; no retry'
        elapsed=time.monotonic()-tick;p=output/task/'result.json'
        return dict(task=task,returncode=code,error=error,process_wall_seconds=elapsed,retained_after_run=remaining[task]-elapsed,
            result_path=str(p),result_sha256=sha(p) if p.exists() else None,log_path=str(log),log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    after={a['task']:a['retained_after_run'] for a in attempts}
    ledger=dict(schema='background_native_parameter_selection_ledger_v1',status='complete' if all(a['returncode']==0 for a in attempts) else 'failed_or_incomplete',
        plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),attempts=attempts,
        retained_local_fit_seconds=after,new_observer_fits=0,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);write_json(claim,dict(status='spent',ledger_path=str(output/'outer_ledger.json'),ledger_sha256=sha(output/'outer_ledger.json')))
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',type=Path);p.add_argument('--task');p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);p.add_argument('--registration',type=Path);a=p.parse_args()
    if a.worker:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=1.):value=worker(a.worker,a.task)
        raise SystemExit(0 if value['status']=='ownTRAIN_native_parameter_selection_locked' else 2)
    value=run(a.bank,a.output,a.registration);print(json.dumps(value));raise SystemExit(0 if value['status']=='complete' else 2)
