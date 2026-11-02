"""Calibrate registered head/reference observers on ownTRAIN, never held rows.

Requires the independently verified native transfer. No new neural/connector
fit, old numerical-budget reset or implicit scientific retry occurs here.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,json,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.native_link_human_comparison import training_rows,native_rows,calibrate_train,context_native,CONTEXTS
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.kaggle_parallel_vision import write_json


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def check_native(bank_path,registration):
    bank=read(bank_path)
    if (bank.get('schema')!='native_link_K4_full_Wang_R1_bank_v1' or bank.get('status')!='verified'
            or bank['collector_sha256']!=sha(ROOT/'tools/collect_native_link.py')
            or bank['jobs_manifest_sha256']!=registration['native_jobs']['sha256']):
        raise ValueError('Independently verified exact human-head native bank required')
    heads={}
    for e in bank['candidates']:
        if not e['readout_eligible'] or e['native_paths']!=720 or e['native_repeats_per_image']!=1:
            raise ValueError('Incomplete or control-ineligible native head')
        if sha(e['endpoint_path'])!=e['endpoint_sha256'] or e['context'] in heads:raise ValueError('Changed/duplicate native paths')
        heads[e['context']]=read_native(e['endpoint_path'])
    if set(heads)!=set(CONTEXTS):raise ValueError('All ten preregistered K4 contexts required')
    reference_bank=read(registration['reference_bank']['path'])
    entry=next(e for e in reference_bank['jobs'] if e['task']=='4class')
    if reference_bank['status']!='verified' or not entry['readout_eligible'] or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Complete preserved matching reference required')
    reference=[r for r in read_native(entry['endpoint_path']) if r['repeat']==0]
    for rows in [reference,*heads.values()]:
        if len(rows)!=720 or {r['index'] for r in rows}!=set(range(720)):raise ValueError('Every720presented image must occur once')
        if any(r['native_seed']!=2026110201 or r['repeat']!=0 or r['split']!='test_noisy' for r in rows):raise ValueError('Native stream scope changed')
    original={r['index']:r for r in reference}
    for rows in heads.values():
        for row in rows:
            old=original[row['index']]
            if any(row[k]!=old[k] for k in ('slot','label','source_id','noise_level','native_seed')):
                raise ValueError('Head/reference image or random stream pairing changed')
    return reference,heads


def worker(plan_path,grouping):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);out=Path(plan['output'])/grouping;out.mkdir();tick=time.monotonic()
    result=dict(status='running',grouping=grouping,contexts=[],held_evaluation_performed=False,goal_complete=False)
    def progress(data):
        if time.monotonic()-tick>plan['worker_watchdog_seconds']:raise TimeoutError('Worker save watchdog')
        value=dict(data,grouping=grouping,elapsed_seconds=time.monotonic()-tick)
        write_json(out/'progress.json',value);print('HUMAN_NATIVE_OBSERVER '+json.dumps(value),flush=True)
    try:
        for name,digest in plan['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Registered observation source changed')
        reg=read(plan['registration']['path'])
        if binding(plan['registration']['path'])!=plan['registration']:raise ValueError('Registration changed')
        protocol=checked_protocol(reg['protocol']['path'])
        if binding(plan['native_bank']['path'])!=plan['native_bank']:raise ValueError('Verified bank changed')
        reference,heads=check_native(plan['native_bank']['path'],reg)
        from behavioral.research.pooled_protocol import read_rows
        rows=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class']
        if len(rows)!=14400 or len({r['subject_id'] for r in rows})!=20:raise ValueError('All original20subjects/14400rows required')
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for fold in protocol['tasks']['4class']['folds'][grouping]:
                name=grouping+'_'+str(fold['fold']);train=training_rows(rows,fold,grouping)
                chosen=context_native(reference,heads,name);folder=out/name;folder.mkdir()
                entry=dict(name=name,grouping=grouping,fold=int(fold['fold']),training_signature=fold['train_signature'],
                    pipeline_uses_new_head=name in CONTEXTS,models={},held_evaluation_performed=False)
                for arm,values in [('reference',reference),('pipeline',chosen)]:
                    if arm=='pipeline' and name not in CONTEXTS:
                        entry['models'][arm]=dict(reused_exactly_from='reference',TRAIN_result=entry['models']['reference']['TRAIN_result'])
                        continue
                    def update(d):progress(dict(d,context=name,arm=arm,contexts_done=len(result['contexts'])))
                    nf=native_rows(values,fold,grouping);progress(dict(phase='start_context',context=name,arm=arm))
                    fitted=calibrate_train(train,nf,4,fold,folder/arm,limits=reg['per_fit_watchdog_seconds'],progress=update)
                    path=folder/arm/'TRAIN_result.json';entry['models'][arm]=dict(TRAIN_result=binding(path),status=fitted['status'])
                result['contexts'].append(entry);write_json(out/'TRAIN_task.json',result)
        valid=all(m.get('status')=='TRAIN_calibrations_locked' or m.get('reused_exactly_from')=='reference'
            for c in result['contexts'] for m in c['models'].values())
        result['status']=('TRAIN_observers_locked' if valid else 'TRAIN_attempts_complete_with_invalid_calibrations') if len(result['contexts'])==5 else 'incomplete'
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result['worker_seconds']=time.monotonic()-tick;write_json(out/'TRAIN_task.json',result);return result


def run(bank,registration,output):
    bank,registration,output=map(lambda p:Path(p).resolve(),(bank,registration,output))
    if output.exists():raise FileExistsError('Inspect an existing attempt; no unchanged retry')
    reg=read(registration)
    for key in ('protocol','reference_bank','native_jobs','authorization','prior_ledger'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Bound '+key+' changed')
    if reg['primary_confidence']!='parametric' or reg['source_policy']!='qualified_ownTRAIN_native_link_head_else_matched_reference_R1':
        raise ValueError('Prospective head/family policy required')
    checked_protocol(reg['protocol']['path']);check_native(bank,reg)
    if shutil.disk_usage(ROOT.anchor).free<reg['local_output_forecast_bytes']+reg['save_reserve_bytes']:
        raise OSError('Insufficient room for observer outputs and preserved artifact reserve')
    output.mkdir(parents=True)
    names=('tools/fit_native_link_observers.py','behavioral/research/native_link_human_comparison.py',
        'behavioral/research/human_native_comparison.py','behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py',
        'behavioral/pilot/observation.py','behavioral/research/pooled_protocol.py','tools/summarize_pooled_human_fit.py')
    plan=dict(schema='native_link_K4_ownTRAIN_observers_v1',output=str(output),registration=binding(registration),
        native_bank=binding(bank),source_sha256={n:sha(ROOT/n) for n in names},maximum_processes=2,
        threads_per_process=1,worker_watchdog_seconds=reg['worker_watchdog_seconds'],held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    def one(grouping):
        tick=time.monotonic();log=output/(grouping+'.log')
        with log.open('w',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--grouping',grouping],
                cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=reg['worker_watchdog_seconds']).returncode
            except subprocess.TimeoutExpired:code=-1
        path=output/grouping/'TRAIN_task.json'
        return dict(grouping=grouping,returncode=code,process_seconds=time.monotonic()-tick,
            result=binding(path) if path.exists() else None,log=binding(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('source','subject')))
    ledger=dict(status='TRAIN_attempts_terminal',attempts=attempts,plan=binding(output/'plan.json'),
        new_process_seconds={'3class':0.,'4class':sum(a['process_seconds'] for a in attempts)},
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,local_numerical_cap_seconds_per_task=None,
        independent_TRAIN_observer_review_pending=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--grouping',choices=('source','subject'))
    for key in ('bank','registration','output'):p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    if a.worker_plan:r=worker(a.worker_plan,a.grouping)
    else:
        if not all((a.bank,a.registration,a.output)):p.error('Bank,registration andoutput required')
        r=run(a.bank,a.registration,a.output)
    print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status'] in ('TRAIN_observers_locked','TRAIN_attempts_terminal','TRAIN_attempts_complete_with_invalid_calibrations') else 2)
