"""Matched original ownTRAIN counts/reference maps for the native noise test.

Visual TRAIN and behavioral ownTRAIN remain separate. The frozen visual head
does not learn from human outcomes. Only the subsequent local physical-model
selection and empirical reporting maps may use original ownTRAIN responses.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.human_spike_bridge import human_counts
from behavioral.research.wang_bo_observation import own_pilot_rows
from tools.fit_wang_bo_observers import checked_inputs as original_reference_inputs
from tools.fit_pooled_observation import read_native
from tools.check_native_precision_metrics import frequencies
from tools.native_step_behavior_inputs import choice_scores,choice_fields,choice_gate

ROOT=Path(__file__).resolve().parents[1]
CONTEXTS={f'{g}_{i}' for g in ('source','subject') for i in range(5)}
ARMS=('bgvar-1p5','bgvar-2')


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered immutable behavior input changed')
    return read(spec['path'])


def reference_inputs(policy,task):
    geometry=bound(policy['original_observer_geometry'])
    ledger=bound(policy['reference_observer_ledger']);seal=bound(policy['reference_TRAIN_review'])
    if (ledger['status']!='TRAIN_attempts_terminal' or ledger['registration']!=policy['original_observer_geometry']
            or seal['observer_ledger']!=policy['reference_observer_ledger'] or seal['status']!='verified'
            or seal['held_evaluation_performed']):
        raise ValueError('Original complete independently sealed ownTRAIN reference maps required')
    for name,digest in geometry['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Original observer geometry interpretation changed')
    protocol,ids,samples,arms=original_reference_inputs(geometry,task)
    old=bound(next(a['result'] for a in ledger['attempts'] if a['task']==task))
    if {c['name'] for c in old['contexts']}!=CONTEXTS:raise ValueError('All original five source plus five subject contexts required')
    return protocol,ids,samples,arms['reference'],old


def checked_inputs(policy,task,bank_path):
    protocol,ids,samples,reference,old=reference_inputs(policy,task)
    if Path(bank_path).resolve()!=Path(policy['prospective_native_bank']).resolve():raise ValueError('Wrong physical native bank')
    collector=policy.get('native_collector','tools/collect_background_variance_repair.py')
    if collector not in ('tools/collect_background_variance_repair.py','tools/collect_background_variance_construction.py'):
        raise ValueError('Explicit reviewed native collector required')
    bank=read(bank_path)
    if (bank.get('schema')!='native_background_variance_R3_bank_v29' or bank['status']!='verified'
            or bank['jobs_manifest_sha256']!=policy['native_jobs']['sha256']
            or bank['collector_sha256']!=policy['native_source_sha256'][collector]
            or len(bank['jobs'])!=6 or any(e['status']!='verified' for e in bank['jobs'])
            or bank['native_data_paths']!=2520):
        raise ValueError('Complete independently verified two-task R3 native bank required')
    for name,digest in policy['native_source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered native interpretation changed')
    jobs=bound(policy['native_jobs']);job=next(j for j in jobs['jobs'] if j['tasks']==[task])
    entries=[v for v in bank['candidates'] if v['task']==task]
    if {v['candidate']['id'] for v in entries}!=set(ARMS) or len(entries)!=2:
        raise ValueError('Exactly the two prospective variance points required')
    points={}
    for entry in entries:
        if (entry['image_indices']!=ids or entry['native_repeats_per_image']!=3
                or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
            raise ValueError('Model/source/noise/R3 support changed')
        rows=read_native(entry['endpoint_path'])
        frequencies(rows,ids,samples,int(task[0]),job['decision_readout'])
        points[entry['candidate']['id']]=dict(entry=entry,rows=rows,policy=job['decision_readout'])
    return protocol,ids,samples,reference,old,points,bank


def context_inputs(task,grouping,fold,human,pilot,samples,reference,oldtask,points,arm):
    if arm not in ARMS or grouping not in ('source','subject'):raise ValueError('Registered context/point required')
    k=int(task[0]);name=grouping+'_'+str(fold['fold']);sources={samples[i]['source_id'] for i in pilot}
    train,proof=own_pilot_rows(human,fold,grouping,sources)
    old=next(c for c in oldtask['contexts'] if c['name']==name)
    if proof!=old['TRAIN_proof']:raise ValueError('Original reference TRAIN signature changed')
    ids=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
    info=points[arm];entry=info['entry'];new=[r for r in info['rows'] if r['index'] in set(ids)]
    baseline=[r for r in reference['rows'] if r['index'] in set(ids)]
    p,lookup,_=frequencies(new,ids,samples,k,info['policy'])
    rp,old_lookup,_=frequencies(baseline,ids,samples,k,info['policy'])
    for key,row in lookup.items():
        if any(row[n]!=old_lookup[key][n] for n in ('index','repeat','source_id','label','noise_level','slot','native_seed')):
            raise ValueError('Candidate/reference paths do not use paired actual streams')
    counts=human_counts(train,samples,k)
    scores=dict(candidate=choice_scores(counts,p,samples,ids),reference=choice_scores(counts,rp,samples,ids))
    fields={a:choice_fields(v,k) for a,v in scores.items()}
    allowed,differences=choice_gate(fields['candidate'],fields['reference'],entry['readout_eligible'])
    model=bound(old['models']['reference']['TRAIN_result'])
    record=model['calibrations']['parametric']['training']
    for field,left in [('human_response_matrix',scores['reference']['human_matrix']),('native_response_matrix',scores['reference']['model_matrix'])]:
        np.testing.assert_allclose(left,record[field],rtol=0,atol=1e-12)
    if any(abs(scores['reference'][f]-record[f])>1e-12 for f in ('choice_jsd','accuracy_mae')):
        raise ValueError('Reused reference calibration has different underlying native choices')
    return dict(name=name,train=train,native=new,TRAIN_proof=proof,old=old,
        native_eligible=entry['readout_eligible'],choice_gate_passed=allowed,
        choice_guard_differences=differences,choice_scores=scores,
        native_endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']),
        candidate=entry['candidate'],task_choices=k,head_complexity_penalty=0.)
