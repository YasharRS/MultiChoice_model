"""Independent scalar nominal-response and deterministic threshold selection."""
import argparse
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.case_locked_readout import apply_policy
from tools.calibrate_time_scale_control_readout import inputs,control_batches,bind,bound
from tools.kaggle_parallel_vision import write_json


def scalar_preference(items,choice):
    selected=[i for i,item in enumerate(items) if item is not None and item.get('control')=='preferred']
    n=len(selected)
    unique=sum(int(choice[i])>=0 for i in selected)/n
    accuracy=sum(int(choice[i])==items[i]['preferred'] for i in selected)/n
    recall=[]
    for c in range(3):
        ids=[i for i in selected if items[i]['preferred']==c]
        recall.append(sum(int(choice[i])==c for i in ids)/len(ids) if ids else 0.)
    return dict(n=n,unique_fraction=unique,preferred_accuracy=accuracy,recall=recall,
        eligible=unique>=.5 and accuracy>1/3 and all(v>0 for v in recall))


def review(selection,output):
    selection,output=Path(selection).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent control review')
    tick,cpu=time.monotonic(),time.process_time();producer=bound(bind(selection))
    reg,bank,manifest,state=inputs(producer['registration']['path'])
    expected={v['candidate']['id'] for v in bank['candidates']}
    if len(producer['cases'])!=4 or {v['original_candidate']['id'] for v in producer['cases']}!=expected:
        raise ValueError('All four original failures must remain in view')
    checked=[]
    for case in producer['cases']:
        job,batches=control_batches(reg,manifest,state,case['original_candidate']['id'])
        if [v['threshold_hz'] for v in case['table']]!=reg['thresholds_hz']:
            raise ValueError('Bounded prospective threshold set changed')
        feasible=[]
        for saved in case['table']:
            h=saved['threshold_hz'];policy=dict(job['decision_readout'],threshold_hz=h)
            background=preferred=None
            for item in batches:
                decoded=apply_policy(item['rates'],item['clock'],policy,window_ms=1000.)
                if item['batch']['phase']=='background_control':background=sum(not bool(v) for v in decoded['timeout'])
                else:preferred=scalar_preference(item['batch']['items'],decoded['choice'])
            if background!=saved['background_crossings'] or any(preferred[k]!=saved['preferred_control'][k] for k in preferred):
                raise ValueError('Independent scalar nominal-response check differs')
            eligible=background<=1 and preferred['eligible']
            if eligible!=saved['eligible']:raise ValueError('Original control acceptance changed')
            if eligible:feasible.append(h)
        chosen=sorted(feasible,key=lambda h:(abs(h-20.),-h))[0] if feasible else None
        if chosen!=case['selected_threshold_hz']:raise ValueError('Deterministic neural-only selection changed')
        expected_policy=None if chosen is None else dict(job['decision_readout'],threshold_hz=chosen)
        if case['selected_policy']!=expected_policy:raise ValueError('A dwell/gate/window parameter changed')
        checked.append(dict(candidate_id=case['original_candidate']['id'],selected_threshold_hz=chosen,
            eligible_thresholds=feasible,status='verified'))
    result=dict(schema='independent_neural_control_readout_selection_v29',status='verified',selection=bind(selection),
        registration=producer['registration'],checked=checked,all_original_fixed20_failures_retained=True,
        new_model_combinations=sum(c['selected_threshold_hz'] is not None for c in checked),
        no_image_or_human_outcome_selection=True,new_neural_paths=0,new_observer_fits=0,
        original_control_acceptance_unchanged=True,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=review(a.selection,a.output)
    print(__import__('json').dumps(dict(status=v['status'],new_model_combinations=v['new_model_combinations'])))
