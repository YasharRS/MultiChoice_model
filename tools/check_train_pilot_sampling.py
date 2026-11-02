"""Exact TRAIN-only sampling reference, never simulated Wang repetitions.

Enumerate one hypothetical human-choice draw for each pilot image. This is
expected Monte Carlo error for an idealized oracle, NOT a universal error floor
or a replacement for native R10, original margins, or model qualification.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
import argparse,itertools,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.distance import jensenshannon
from tools.review_drive_time_native_choices import binding,bound
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json


def oracle_reference(counts,label):
    counts=np.asarray(counts,dtype=float)
    if counts.ndim!=2 or len(counts)>3 or not len(counts) or counts.shape[1] not in (3,4):raise ValueError('At most three original pilot images required')
    if not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts.sum(axis=1)<=0):raise ValueError('Finite positive TRAIN mass required')
    n,k=counts.shape;mass=counts.sum(axis=1);prob=counts/mass[:,None];target=counts.sum(axis=0)/mass.sum()
    states=np.asarray(list(itertools.product(range(k),repeat=n)),dtype=int)
    weights=np.prod(prob[np.arange(n)[None,:],states],axis=1)
    frequencies=np.eye(k)[states].transpose(0,2,1)@mass/mass.sum()
    assert abs(weights.sum()-1)<1e-12
    np.testing.assert_allclose(weights@frequencies,target,atol=1e-12,rtol=0)
    js=jensenshannon(target[None,:],frequencies,base=2,axis=1)**2
    error=np.abs(frequencies[:,label]-target[label])
    return dict(images=n,enumerated_states=len(states),probability_mass=float(weights.sum()),
        expected_R1_choice_JSD=float(weights@js),expected_R1_accuracy_MAE=float(weights@error),
        human_probability_target=target.tolist(),hypothetical_expected_response=target.tolist(),
        actual_native_repetitions=0,universal_lower_bound_claimed=False)


def check(registration,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output)
    if output.exists():raise FileExistsError('Preserve every diagnostic')
    reg=read(registration)
    if reg['schema']!='registered_TRAIN_R1_oracle_sampling_reference_v1':raise ValueError('Explicit diagnostic scope required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered diagnostic source changed')
    review=bound(reg['native_TRAIN_review']);independent=bound(reg['independent_review'])
    assert independent['status']=='verified' and independent['review']==reg['native_TRAIN_review']
    inputs=bound(reg['inputs']);plans={task:bound(spec) for task,spec in inputs['tasks'].items()};records=[]
    for entry in review['records']:
        task=entry['task'];plan=plans[task];context=next(c for c in plan['contexts'] if c['name']==entry['context'])
        assert binding(context['targets']['path'])==context['targets']
        with np.load(context['targets']['path'],allow_pickle=False) as z:counts=z['full'].copy()
        rows=[json.loads(line) for line in Path(entry['endpoint']['path']).read_text().splitlines() if line.strip()]
        ids=[r['index'] for r in rows];samples=plan['features']['samples'];groups=[]
        for noise,label in entry['candidate']['groups']:
            use=[i for i in ids if samples[i]['noise_level']==noise and samples[i]['label']==label]
            assert len(use)==3 and len({samples[i]['source_id'] for i in use})==3
            groups.append(dict(noise=noise,label=label,**oracle_reference(counts[use],label)))
        records.append(dict(task=task,context=entry['context'],groups=groups,
            expected_R1_choice_JSD=float(np.mean([g['expected_R1_choice_JSD'] for g in groups])),
            expected_R1_accuracy_MAE=float(np.mean([g['expected_R1_accuracy_MAE'] for g in groups])),
            actual_matched_gain_JSD=entry['candidate']['choice_jsd'],actual_original_gain_JSD=entry['original_gain']['choice_jsd'],
            actual_reference_JSD=entry['reference']['choice_jsd'],analytic_noimage_JSD=entry['noimage']['choice_jsd']))
    summary={}
    for task in plans:
        use=[r for r in records if r['task']==task and r['context'].startswith('source_')]
        summary[task]={key:float(np.mean([r[key] for r in use])) for key in (
            'expected_R1_choice_JSD','expected_R1_accuracy_MAE','actual_matched_gain_JSD','actual_original_gain_JSD','actual_reference_JSD','analytic_noimage_JSD')}
    result=dict(schema='exact_TRAIN_R1_human_oracle_sampling_reference_v1',status='verified',created_at=datetime.now(timezone.utc).isoformat(),
        registration=binding(registration),records=records,source_context_means=summary,
        interpretation='Exact expectation under independent hypothetical draws from ownTRAIN human choice probabilities. It is not a universal lower bound; deterministic allocation or dependence can yield different finite-sample errors. Analytic noimage has no corresponding Monte Carlo variance. Original gates/margins remain unchanged.',
        random_draws_performed=0,actual_native_repetitions_generated=0,acceptance_criteria_changed=False,
        held_human_outcomes_read=False,human_raw_upload=False,new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
        prior_ledger=reg['prior_ledger'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,all_prior_costs_retained=True)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.registration,a.output);print(dict(status=r['status'],summary=r['source_context_means'],goal_complete=False))
