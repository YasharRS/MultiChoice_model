"""Describe the measured ownTRAIN choice envelope; never propose or fit a model.

The cell-wise oracle is deliberately unattainable: different cells may borrow
different actual parameter points. It is a diagnostic lower bound over this
finite R1 bank, not a bound on Wang's capabilities or a new prediction model.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.distance import jensenshannon
from tools.score_goal33_native_point import prepare,read,bind,bound
from behavioral.pilot.observation import make_native
from tools.kaggle_parallel_vision import write_json


def envelope(human, measured, labels):
    h,p,y=np.asarray(human,float),np.asarray(measured,float),np.asarray(labels,int)
    if (h.ndim!=2 or p.ndim!=3 or p.shape[1:]!=h.shape or len(p)==0
            or len(y)!=len(h) or np.any(y<0) or np.any(y>=h.shape[1]-2)
            or not np.isfinite(h).all() or not np.isfinite(p).all()
            or np.any(h<0) or np.any(p<0)
            or not np.allclose(h.sum(1),1,rtol=0,atol=1e-12)
            or not np.allclose(p.sum(2),1,rtol=0,atol=1e-12)):
        raise ValueError('Aligned complete human/native response matrices required')
    acc=np.abs(p[:,np.arange(len(y)),y]-h[np.arange(len(y)),y])
    jsd=np.array([[jensenshannon(a,b,base=2)**2 for a,b in zip(h,point)] for point in p])
    # These minima are separately optimistic; they need not share any point.
    return dict(sampled_point_accuracy_MAE=acc.mean(1).tolist(),
        sampled_point_choice_JSD=jsd.mean(1).tolist(),
        separate_cell_oracle_accuracy_MAE=float(acc.min(0).mean()),
        separate_cell_oracle_choice_JSD=float(jsd.min(0).mean()),
        cell_accuracy_min=p[:,np.arange(len(y)),y].min(0).tolist(),
        cell_accuracy_max=p[:,np.arange(len(y)),y].max(0).tolist(),
        cell_response_min=p.min(0).tolist(),cell_response_max=p.max(0).tolist(),
        cell_human_accuracy=h[np.arange(len(y)),y].tolist(),
        human_response=h.tolist(),
        observed_human_accuracy_outside_range=((h[np.arange(len(y)),y]<p[:,np.arange(len(y)),y].min(0))
            |(h[np.arange(len(y)),y]>p[:,np.arange(len(y)),y].max(0))).tolist(),
        cell_oracle_is_one_realizable_model=False,global_Wang_impossibility_established=False)


def audit(registration,output):
    if Path(output).exists():raise FileExistsError('Preserve every diagnostic')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    if reg['source']!=bind(__file__) or reg['held_outcomes_used'] or reg['expected_points_per_task']!=12:
        raise ValueError('Explicit twelve-point ownTRAIN diagnostic registration required')
    rows=[]
    for task,state_spec in reg['states'].items():
        state=bound(state_spec);records=state['records'];matrices=[];points=[];target=None;groups=None
        if len(records)!=12 or state['identity']['task']!=task:raise ValueError('Actual full point bank required')
        for record in records:
            score=bound(record['measurement'])
            if score['task']!=task or score['held_human_outcomes_read'] or not score['actual_native_objective']:
                raise ValueError('Only actual same-context measurements permitted')
            if score['status']=='native_control_infeasible':continue
            if score['status'] not in ('valid','measured_infeasible'):raise ValueError('Numerical failure is not a valid score')
            data=prepare(reg['objective']['path'],score['native_bank']['path'],score['reference_bank']['path'],task,score['parameter_key'])
            if not data['gate']['controls_eligible']:raise ValueError('Invalid physical controls entered envelope')
            native=make_native(data['rows'],int(task[0]))
            if target is None:target=data['target'];groups=list(target.groups);margins=data['fold']['human_human_margins']
            if list(native.groups)!=groups or list(data['target'].groups)!=groups:
                raise ValueError('Class/noise ordering changed')
            np.testing.assert_array_equal(data['target'].matrix,target.matrix)
            matrices.append(native.matrix)
            points.append(dict(trial_index=record['trial_index'],measurement=record['measurement'],status=score['status'],J=score['objective']))
        result=envelope(target.matrix,np.asarray(matrices),[g[1] for g in groups])
        rows.append(dict(task=task,context='source_0',states=state_spec,eligible_sampled_points=len(points),
            points=points,groups=groups,original_TRAIN_margins=margins,envelope=result,
            separate_oracle_HH_ratios=dict(choice_jsd=result['separate_cell_oracle_choice_JSD']/margins['choice_jsd'],
                accuracy=result['separate_cell_oracle_accuracy_MAE']/margins['accuracy'])))
    value=dict(schema='actual_finite_ownTRAIN_choice_envelope_v1',status='verified_descriptive_not_model_selection',
        registration=bind(registration),rows=rows,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_fits=0,new_native_paths=0,held_outcomes_used=False,new_parameter_or_model_selected=False,
        R1_uncertainty_unknown=True,confidence_or_time_not_rescored=True,
        limitation='Finite sampled R1 envelope only; not a global parameter bound, predictive validation, fair tuned simpler-model comparison or proof that Wang is unnecessary.',
        human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();v=audit(a.registration,a.output)
    print(json.dumps(dict(status=v['status'],tasks=[dict(task=r['task'],eligible_points=r['eligible_sampled_points'],oracle_HH=r['separate_oracle_HH_ratios']) for r in v['rows']])))
