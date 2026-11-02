"""Save every held native-path report prediction, without participant rows."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.common import read
from behavioral.pilot.observation import make_native,quadrature
from behavioral.research.mean_confidence_transfer import point_predictions
from tools.confidence_transfer_common import load_task,require
from tools.compare_mean_confidence_transfer import route,require_TRAIN_review
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def export(comparison,output):
    comparison,output=Path(comparison).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Retain old prediction exports')
    c=read(comparison);require(c['registration']);require(c['TRAIN_review']);reg=read(c['registration']['path']);proof=read(c['TRAIN_review']['path'])
    require_TRAIN_review(proof,reg['fit_plan'],reg['fit_ledger']);plan=read(reg['fit_plan']['path']);require(plan['registration'])
    fitreg=read(plan['registration']['path']);fits=Path(reg['fit_plan']['path']).parent;locked={(r['task'],r['context'],r['arm']):r['selected'] for r in proof['selection']}
    output.mkdir();files=[];total=0;checks=0;physical=set();z=quadrature(0)
    for task in ('3class','4class'):
        protocol,_,views=load_task(fitreg,task);k=int(task[0]);p=output/(task+'_held_native_predictions.jsonl')
        count=0
        with p.open('x',encoding='utf-8') as out:
          for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
              name=f"{grouping}_{fold['fold']}"
              for arm in ('reference','pipeline'):
                v=views[name,arm];nv=[r for r in v['native'] if r['source_id'] in fold['validation_ids']] if grouping=='source' else v['native'];n=make_native(nv,k)
                t=np.array(v['old_calibration']['theta']);dt=np.exp(n.log_latency+t[0])*np.exp(t[1]*z[:,0]).mean();rt=dt+np.exp(t[2]+t[3]*z[:,1]).mean()
                old=(100*expit(t[4]+t[5]*n.log_gap[:,None]+t[6]*z[None,:,2])).mean(1)
                values={'old_gap':old}
                for family in ('geometry','selected'):
                    m=route(fits,task,name,arm,family,locked[task,name,arm]);values[family]=point_predictions(n,m) if m is not None else old
                oldfit=read(v['old_TRAIN_result']['path']);hist=next(x for x in oldfit['calibrations'] if x['kind']=='histogram')['calibration']['confidence']
                values['old_histogram']=np.interp(np.expm1(n.log_gap),hist['x'],hist['y'])
                for family,points in values.items():
                    record=next(f for f in c['results'][task][grouping][arm][family]['folds'] if f['fold']==fold['fold'])
                    for curve in record['curves']:
                        ids=[j for j,i in enumerate(n.valid_indices) if (nv[i]['noise_level'],nv[i]['label'])==(curve['noise_level'],curve['label'])]
                        for key,array in [('C',points),('DT',dt),('RT',rt)]:
                            if ids:
                                actual=float(np.average(array[ids],weights=n.weights[n.valid_indices[ids]]))
                                np.testing.assert_allclose(actual,curve['model'][key],rtol=0,atol=1e-9);checks+=1
                            elif curve['model'][key] is not None:raise ValueError('Missing native decision received a fabricated report')
                valid={int(i):j for j,i in enumerate(n.valid_indices)}
                for i,r in enumerate(nv):
                    j=valid.get(i);a=r['physical_native_path'];physical.add((a['ref'],a['version'],a['batch'],a['slot'],a['seed']))
                    row=dict(task=task,outer_grouping=grouping,outer_fold=fold['fold'],arm=arm,source_id=r['source_id'],noise_level=r['noise_level'],label=r['label'],
                        image_index=r['index'],repeat=r['repeat'],physical_native_path=a,choice=r['choice'],tie=r['tie'],timeout=r['timeout'],
                        neural_latency_s=r['L_s'],gap_hz=r['gap_hz'],empirical_predicted_mean_DT_s=float(dt[j]) if j is not None else None,
                        empirical_predicted_mean_RT_s=float(rt[j]) if j is not None else None,
                        predicted_mean_confidence={f:float(values[f][j]) if j is not None else None for f in values},
                        selected_confidence_family=locked[task,name,arm],no_participant_outcomes=True)
                    if j is not None and (row['empirical_predicted_mean_DT_s']<=0 or row['empirical_predicted_mean_RT_s']<row['empirical_predicted_mean_DT_s']
                            or any(not 0<=x<=100 for x in row['predicted_mean_confidence'].values())):raise ValueError('Report prediction domain violated')
                    out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');count+=1
        files.append(dict(**binding(p),logical_predictions=count));total+=count
    expected=2*((540+5*540)+(720+5*720))
    if total!=expected:raise ValueError('All source/subject held prediction views required')
    manifest=dict(schema='held_native_path_confidence_predictions_v1',status='verified',comparison=binding(comparison),TRAIN_review=c['TRAIN_review'],
        files=files,logical_context_predictions=total,distinct_existing_physical_paths=len(physical),new_neural_paths=0,
        aggregate_C_DT_RT_replay_checks=checks,actual_native_repeats_per_image_per_head=1,
        subject_fold_prediction_views_are_not_additional_native_repetitions=True,participant_rows_or_outcomes_exported=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=export(a.comparison,a.output);print(json.dumps({k:r[k] for k in ('status','logical_context_predictions','aggregate_C_DT_RT_replay_checks')}))
