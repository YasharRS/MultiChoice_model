"""Exploratory late-gated dominance on preserved full-neuron trajectories.

Hold circuit, input, availability gate and activity threshold fixed. Change only
the decision-competition rule. These are readout views of the same actual paths,
not additional neural repetitions or a completed human choice/time/confidence
fit. Historical simultaneous-crossing outcomes remain immutable.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from collections import Counter
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import choice_matrix,balanced_weights,summary_distance,make_target,make_native
from behavioral.research.study import folds
from behavioral.research.dominance_readout import population_order,dominance_readout
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.partial_choice import best_completion
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory

MARGINS=(1/24,5.,10.,20.)  # Half one spike-count rate quantum, then the old dominance grid.


def late_rule(ordered,clock,*,threshold_hz,window_ms,gate_fraction,margin_hz):
    gate=50.+window_ms*gate_fraction
    result=dominance_readout(ordered,clock,threshold_hz=threshold_hz,margin_hz=margin_hz,stimulus_on_ms=gate)
    result['neural_latency_ms']=result['crossing_time_ms']-50.
    result['pre_stimulus_crossing']=np.any((ordered['largest']>threshold_hz)&
        (ordered['largest']-ordered['runner_up']>margin_hz)&(np.asarray(clock)<50.)[None],axis=1)
    return result


def choice_scores(human,rows,k,maps):
    records=[]
    for kind,mapping in maps.items():
        field='source_id' if kind=='source' else 'subject_id'
        for number in range(5):
            held=[r for r in human if mapping[r[field]]==number]
            native=[r for r in rows if kind=='subject' or mapping[r['source_id']]==number]
            target=make_target(held,k);n=make_native(native,k)
            conditions=Counter((noise,label) for (_,noise),label in
                {(r['source_id'],float(r['noise_level'])):r['true_label_vision'] for r in held}.items())
            bounds={}
            for repeats in (10,20):
                values=[]
                for i,group in enumerate(target.groups):
                    counts=np.zeros(k+2,dtype=int)
                    for r in native:
                        if (float(r['noise_level']),r['label'])==group:
                            counts[r['choice'] if r['choice']>=0 else k if r['tie'] else k+1]+=1
                    values.append(best_completion(target.matrix[i],counts,conditions[group]*repeats)['optimistic_choice_lower_bound'])
                bounds[str(repeats)]=float(np.mean(values))
            records.append(dict(grouping=kind,fold=number,choice_jsd=summary_distance(target,n.groups,n.matrix,{})['choice_jsd'],bounds=bounds))
    return dict(actual_partial_cv_choice_jsd=float(np.mean([r['choice_jsd'] for r in records])),folds=records,
        optimistic_completion_bounds={str(n):float(np.mean([r['bounds'][str(n)] for r in records])) for n in (10,20)})


def audit(jobs,state,proof,human_root,task,output):
    jobs,state,proof,human_root,output=map(Path,(jobs,state,proof,human_root,output))
    if output.exists():raise FileExistsError('Keep distinct readout investigations immutable')
    manifest=read(jobs);verified=read(proof);job=next(j for j in manifest['jobs'] if j['tasks']==[task]);k=int(task[0])
    if verified['status']!='verified' or verified['jobs_manifest_sha256']!=sha(jobs) or verified['cohort_sha256']!=sha(human_root/'cohort.json'):
        raise ValueError('Complete preserved exact native verification required')
    entry=next(e for e in verified['jobs'] if e['task']==task)
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Actual native responses changed')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,read(state)['jobs'][job['job']],state.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:raise ValueError('All published files must be preserved first')
    rows=read_endpoints(entry['endpoint_path']);canonical={(r['batch'],r['slot']):r for r in rows}
    sources={r['source_id'] for r in rows if r['phase']=='subset_repeated_evaluation'}
    human=[r for r in load_rows(human_root,task) if r['source_id'] in sources];maps={kind:folds(human,kind) for kind in ('source','subject')}
    variants={str(m):[] for m in MARGINS};background={};preferred={};spec=job['decision_readout'];output.mkdir(parents=True)
    for batch in job['native_plan']['batches']:
        prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json');inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:rates=causal_rates(a['pool_counts']);clock=a['time_ms']
        ordered=population_order(rates)
        for margin in MARGINS:
            key=str(margin);r=late_rule(ordered,clock,threshold_hz=spec['threshold_hz'],window_ms=batch['setting']['window_ms'],gate_fraction=spec['gate_fraction'],margin_hz=margin)
            if batch['phase']=='background_control':background[key]=int(np.count_nonzero(~r['timeout']))
            if batch['phase']=='rotating_control':preferred[key]=preferred_response(batch['items'],r['choice'],k)
            for slot,item in enumerate(batch['items']):
                if item is None or 'control' in item:continue
                row=dict(canonical[batch['index'],slot]);number=lambda name:float(r[name][slot]) if np.isfinite(r[name][slot]) else None
                row.update(choice=int(r['choice'][slot]),tie=bool(r['tie'][slot]),timeout=bool(r['timeout'][slot]),
                    L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,gap_hz=number('confidence_rate_gap_hz'))
                variants[key].append(row)
    result=dict(schema='exploratory_late_dominance_diagnostic_v1',status='complete',task=task,
        source_proof_sha256=sha(proof),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        tool_sha256=sha(__file__),dominance_algorithm_sha256=sha(ROOT/'behavioral/research/dominance_readout.py'),
        native_paths_per_view=len(next(iter(variants.values()))),new_neural_trials=0,readout_views_are_not_repetitions=True,
        original_rule_unchanged=True,posthoc_exploratory=True,human_full_fit=False,goal_complete=False,
        fixed_activity_threshold_hz=spec['threshold_hz'],fixed_gate_fraction=spec['gate_fraction'],
        scope='Partial internal noisy-subset choice diagnostic only. No observation parameters are fitted; later fixed-neuron repetitions, all-human fitting and full coverage remain required.',variants={})
    old=[r for r in rows if r['phase']=='subset_repeated_evaluation'];result['original_choice']=choice_scores(human,old,k,maps)
    for margin in MARGINS:
        key=str(margin);data=variants[key];n=len(data)
        result['variants'][key]=dict(margin_hz=margin,background_crossings=background[key],preferred_control=preferred[key],
            controls_eligible=background[key]<=1 and preferred[key]['eligible'],
            unique_decisions=sum(r['choice']>=0 for r in data),timeouts=sum(r['timeout'] for r in data),
            response_frequencies=[sum(r['choice']==c for r in data)/n for c in range(k)],
            **choice_scores(human,data,k,maps))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);a=p.parse_args()
    value=audit(a.jobs,a.state,a.proof,a.human_root,a.task,a.output)
    print(json.dumps(dict(original=value['original_choice']['actual_partial_cv_choice_jsd'],
        variants={m:{key:v[key] for key in ('controls_eligible','actual_partial_cv_choice_jsd','unique_decisions','optimistic_completion_bounds')} for m,v in value['variants'].items()})))
