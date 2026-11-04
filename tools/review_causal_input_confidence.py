"""Independent past-Hz replay, original-human means and convex probe proof."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict,Counter
import argparse
import csv
import hashlib
import json
import math
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.v30_native_behavior_inputs import inputs,bound
from tools.kaggle_parallel_vision import write_json


def review(report_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent confidence-information review')
    cpu,tick=time.process_time(),time.monotonic();report=read(report_path);reg=bound(report['registration']);data=bound(report['diagnostic_rows'])
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered information-screen source changed')
    policy,banks,cells,native,contexts=inputs(reg['original_policy']['path'],reg['closed_native_bank_root'])
    if report['native_banks']!=banks:raise ValueError('Actual native bank provenance differs')
    manifest=bound(reg['original_jobs']);protocol=bound(policy['protocol']);humans=defaultdict(list)
    with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            task=r['task']
            if task not in contexts or r['source_id'] not in contexts[task]['source_ids']:continue
            if r['valid_C']!='True':raise ValueError('Original confidence observation is invalid; do not silently trim')
            humans[task,r['source_id'],float(r['noise_level'])].append(float(r['confidence_0_100']))
    from behavioral.research.synaptic_image_plan import load_capsule,reconstruct_plan,DATA_PHASE
    from bridge.synaptic_image_capsule import batch_input
    from decision.config import WangConfig
    checked={};maximum_feature_error=0.
    for task in ('3class','4class'):
        job=next(j for j in manifest['jobs'] if j['tasks']==[task] and j['synaptic_image_design']['amplitude']==2.5)
        capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        cfg=WangConfig(int(task[0]),batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        wanted={cell for cell in reg['cells'] if cells[cell]['task']==task and cell not in reg.get('preserved_invalid_cells',{})}
        features={n:defaultdict(list) for n in wanted};human_indices={r['index'] for n in wanted for r in native[n]}
        rows={n:{(r['index'],r['repeat']):r for r in native[n]} for n in wanted}
        for batch in reconstruct_plan(job,capsule)['batches']:
            if batch['phase']!=DATA_PHASE:continue
            e,g,valid,p,schedule,audit=batch_input(capsule,batch,cfg)
            for slot in valid:
                item=batch['items'][slot];key=item['index'],item['repeat']
                for cell in wanted:
                    row=rows[cell][key]
                    if row['choice']<0:continue
                    stop=min(10000,math.floor(row['L_s']*10000+1e-8))
                    strength=math.log1p(float(np.sum(schedule[500:500+stop,slot,:])*p.sensory_event_scale/stop)) if stop>0 else 0.
                    features[cell][item['index']].append([math.log1p(row['gap_hz']),math.log(max(.0001,row['L_s'])),strength])
        for cell in [n for n in reg['cells'] if cells[n]['task']==task]:
            saved=report['cells'][cell]
            if cell in reg.get('preserved_invalid_cells',{}):
                failure=bound(reg['preserved_invalid_cells'][cell]);groups=defaultdict(list)
                for r in native[cell]:groups[r['index']].append(r)
                missing=[i for i,v in sorted(groups.items()) if not any(r['choice']>=0 for r in v)]
                if missing!=sorted(r['index'] for r in failure['missing_images'][cell]) or saved['status']!='invalid_missing_native_confidence_support' or saved['eligible_for_future_registered_confidence_model']:
                    raise ValueError('Scientific missing-support failure was silently removed or given a score')
                checked[cell]=dict(status='verified_invalid_support_preserved',missing_images=missing,valid_score=None);continue
            records=data[cell];x=np.array([r['x'] for r in records]);y=[]
            for r in records:
                target=humans[task,r['source_id'],r['noise_level']]
                if len(target)!=20:raise ValueError('All20human confidence observations required')
                actual=float(sum(target)/20.);y.append(actual)
                if abs(actual-r['human_C'])>1e-12:raise ValueError('Original-human mean differs')
                v=np.mean(features[cell][r['index']],axis=0)
                error=float(np.max(np.abs(v-r['x'])));maximum_feature_error=max(maximum_feature_error,error)
                if error>1e-10:raise ValueError('Actual strictly-past physical Hz feature differs')
            y=np.asarray(y);assignment={}
            for label in range(int(task[0])):
                sources={r['source_id'] for r in records if r['label']==label}
                order=sorted(sources,key=lambda s:hashlib.sha256(('goal30-causal-strength-source0-seed0|'+s).encode()).hexdigest())
                assignment.update({s:i%5 for i,s in enumerate(order)})
            oof=np.full((2,len(records)),np.nan);fold_errors=[];positive=0
            for f in saved['folds']:
                train=[i for i,r in enumerate(records) if assignment[r['source_id']]!=f['fold']]
                test=[i for i,r in enumerate(records) if assignment[r['source_id']]==f['fold']]
                counts=Counter((records[i]['label'],records[i]['noise_level']) for i in train)
                ww=np.array([1/(len(counts)*counts[records[i]['label'],records[i]['noise_level']]) for i in train])
                mean=np.array([sum(float(x[i,j])*float(w) for i,w in zip(train,ww)) for j in range(3)])
                rms=np.maximum(np.sqrt([sum(float(w)*(float(x[i,j])-mean[j])**2 for i,w in zip(train,ww)) for j in range(3)]),1e-12)
                np.testing.assert_allclose(f['scales']['mean'],mean,rtol=0,atol=1e-10)
                np.testing.assert_allclose(f['scales']['rms'],rms,rtol=0,atol=1e-10)
                zs=(x-mean)/rms
                for m,model in enumerate(f['models']):
                    cols=2+m;a=np.column_stack((np.ones(len(x)),zs[:,:cols]));theta=np.array(model['theta'])
                    if set(model['train_source_ids'])!={records[i]['source_id'] for i in train} or set(model['train_source_ids'])&set(f['held_sources']):
                        raise ValueError('Inner held source entered diagnostic fitting')
                    gradient=np.array([sum(float(w)*float(a[i,j])*(float(a[i]@theta)-float(y[i])) for i,w in zip(train,ww)) for j in range(cols+1)])
                    gradient[1:]+=.01*theta[1:]
                    h=a[train].T@(ww[:,None]*a[train])+np.diag([0.]+[.01]*cols)
                    if np.max(abs(gradient))>1e-8 or np.linalg.eigvalsh(h).min()<=0:raise ValueError('Not the unique convex TRAIN optimum')
                    oof[m,test]=a[test]@theta
                    if m:positive+=theta[-1]>0
                w=1/len(test);fold_errors.append([float(sum(w*(oof[m,i]-y[i])**2 for i in test)) for m in range(2)])
            np.testing.assert_allclose(oof,saved['oof_predictions'],rtol=0,atol=1e-8)
            mse=np.mean((oof-y[None,:])**2,axis=1);groups=defaultdict(list)
            for i,r in enumerate(records):groups[r['label'],r['noise_level']].append(i)
            mae=[float(np.mean([abs(float(np.mean(pred[ii]-y[ii]))) for ii in groups.values()])) for pred in oof]
            gain=1-mse[1]/mse[0];eligible=bool(gain>=.05 and mae[1]<=mae[0]+1e-12 and sum(a[1]<a[0] for a in fold_errors)>=3 and positive>=3)
            np.testing.assert_allclose([mse[0],mse[1],gain,mae[0],mae[1]],
                [saved[n] for n in ('baseline_MSE','additional_strength_MSE','relative_MSE_gain','baseline_macro_class_noise_MAE','additional_macro_class_noise_MAE')],rtol=0,atol=1e-8)
            if eligible!=saved['eligible_for_future_registered_confidence_model']:raise ValueError('Predeclared information gate changed')
            checked[cell]=dict(status='verified',eligible_for_future_registered_confidence_model=eligible,relative_OOF_MSE_gain=float(gain),
                baseline_macro_class_noise_MAE=mae[0],additional_macro_class_noise_MAE=mae[1],new_observer_or_human_fit=False)
    result=dict(schema='independent_causal_confidence_strength_information_review_v30',status='verified_available_invalid_preserved',
        producer=bind(report_path),registration=report['registration'],cells=checked,maximum_physical_prefix_feature_error=maximum_feature_error,
        independent_original_human_means=True,convex_TRAIN_optimality_verified=True,strict_past_tick_schedule_replayed=True,
        no_original_held_outcomes_read=True,no_new_native_paths_or_final_calibration=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],cells=r['cells'])))
