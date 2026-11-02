"""Fit only the K3 contrast cases passing the registered native TRAIN guard.

The existing reference/c1 observers stay byte-exact; no completed observer is
refitted. At most two one-thread workers, no held scoring or native submission.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.human_native_comparison import training_rows,native_rows,calibrate_train
from behavioral.research.pooled_protocol import read_rows
from tools.fit_human_bridge_native import binding,check_native
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.kaggle_parallel_vision import write_json


def inputs(reg):
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered contrast calibration source changed')
    for key in ('protocol','native_bank','TRAIN_guard','baseline_native_bank','baseline_observer_registration','baseline_observer_ledger','baseline_TRAIN_review','prior_ledger'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Registered contrast input changed: '+key)
    guard=read(reg['TRAIN_guard']['path']);bank=read(reg['native_bank']['path'])
    if guard['status']!='eligible_for_TRAIN_observer_calibration' or guard['held_evaluation_performed']:raise ValueError('TRAIN-only eligibility first')
    if bank['status']!='verified' or bank['native_data_paths']!=4320 or bank['collector_sha256']!=sha(ROOT/'tools/collect_human_head_contrast.py'):raise ValueError('Complete native contrast bank required')
    reference,heads=check_native(reg['baseline_native_bank']['path'],read(reg['baseline_observer_registration']['path']))
    cases={}
    for point in guard['candidates']:
        if not point['choice_guard_passed']:continue
        name=point['context'];c=point['contrast_fraction'];entry=next(e for e in bank['candidates'] if e['context']==name and e['contrast_fraction']==c)
        if binding(entry['endpoint_path'])!=point['endpoint'] or sha(entry['endpoint_path'])!=entry['endpoint_sha256'] or not entry['readout_eligible']:raise ValueError('Eligible neural view changed')
        key=name+'_c'+str(c).replace('.','p');cases[key]=dict(context=name,contrast_fraction=c,endpoint=point['endpoint'],TRAIN_signature=point['TRAIN_signature'])
    if not cases:raise ValueError('No qualified contrast may be fitted')
    if sorted(cases)!=sorted(reg['expected_cases']):raise ValueError('The registered four-condition scope changed')
    old=read(reg['baseline_TRAIN_review']['path'])
    if old['status']!='verified' or len(old['checked'])!=28 or old['invalid'] or old['held_evaluation_performed']:raise ValueError('Reuse only independently valid old observer bank')
    return reference,heads,cases


def worker(plan_path,key):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=read(plan['registration']['path'])
    if binding(plan['registration']['path'])!=plan['registration']:raise ValueError('Prepared contrast calibration changed')
    for n,d in plan['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Bound calibration source changed')
    _,_,cases=inputs(reg);case=cases[key];group,number=case['context'].split('_');protocol=checked_protocol(reg['protocol']['path'])
    fold=next(f for f in protocol['tasks']['3class']['folds'][group] if f['fold']==int(number));humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class']
    train=training_rows(humans,fold,group);neural=native_rows(read_native(case['endpoint']['path']),fold,group);output=Path(plan['output'])/key;tick=time.monotonic();cpu=time.process_time()
    def progress(p):write_json(Path(plan['output'])/(key+'_progress.json'),dict(p,case=key,context=case['context'],contrast_fraction=case['contrast_fraction'],elapsed_seconds=time.monotonic()-tick))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        fitted=calibrate_train(train,neural,3,fold,output,limits=reg['per_fit_watchdog_seconds'],progress=progress)
    record=dict(case=case,TRAIN_result=binding(output/'TRAIN_result.json'),status=fitted['status'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'attempt.json',record);return record


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Do not refit an active or completed contrast case')
    reg=read(registration);_,_,cases=inputs(reg)
    if shutil.disk_usage(ROOT.anchor).free<reg['remaining_remote_output_forecast_bytes']+reg['save_reserve_bytes']+reg['output_forecast_bytes']:raise OSError('Combined output/save forecast no longer fits')
    output.mkdir(parents=True)
    names=('tools/fit_human_contrast_cases.py','behavioral/research/human_native_comparison.py','behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py','behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py')
    plan=dict(registration=binding(registration),output=str(output),cases=cases,source_sha256={n:sha(ROOT/n) for n in names},max_processes=2,threads_per_process=1,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    controller=dict(status='running_TRAIN_only',pid=os.getpid(),plan=binding(output/'plan.json'),
        phase='four_eligible_contrast_cases',held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'controller.json',controller)
    def one(key):
        tick=time.monotonic();log=output/(key+'.log')
        with log.open('x',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--case',key],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:code=-1
        attempt=output/key/'attempt.json';record=read(attempt) if attempt.exists() else {}
        return dict(case=key,returncode=code,wall_seconds=time.monotonic()-tick,actual_process_seconds=record.get('actual_process_seconds'),attempt=binding(attempt) if attempt.exists() else None,log=binding(log))
    with ThreadPoolExecutor(max_workers=2) as p:attempts=list(p.map(one,cases))
    ledger=dict(status='TRAIN_contrast_attempts_terminal',plan=binding(output/'plan.json'),attempts=attempts,
        new_process_seconds={'3class':sum(a['actual_process_seconds'] if a['actual_process_seconds'] is not None else a['wall_seconds'] for a in attempts),'4class':0.},
        charged_wall_seconds=sum(a['wall_seconds'] for a in attempts),prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        existing_reference_or_c1_observers_refitted=False,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger)
    controller.update(status='TRAIN_attempts_terminal',ledger=binding(output/'outer_ledger.json'),
        new_process_seconds=ledger['new_process_seconds'],independent_TRAIN_review_pending=True)
    write_json(output/'controller.json',controller);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--case')
    a=p.parse_args();r=worker(a.worker_plan,a.case) if a.worker_plan else run(a.registration,a.output);print(json.dumps(dict(status=r['status'])))
