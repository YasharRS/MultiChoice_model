"""Diagnostic paired choice contrast of actual intrinsic circuits at fixed25Hz.

This preserves the same historical ungated threshold policy for both circuits.
It does not select a new readout or pretend that five paths are ten. Human time
and confidence are not fitted here, and no full-fit acceptance is possible.
"""
from __future__ import annotations
import argparse,json,sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.study import folds
from decision.extended import ExtendedCircuit
from tools.fit_repeated_wang_humans import checked_inputs
from tools.collect_kaggle_wang_results import Inventory
from tools.score_wang_readout_grid import fold_choice_scores


def paired_partial(reference,candidate):
    def key(r):return r['source_id'],float(r['noise_level']),r['repeat']
    lookup={key(r):r for r in reference if r['noise_level']>0}
    if len(lookup)!=sum(r['noise_level']>0 for r in reference):raise ValueError('Reference native paths duplicated')
    paired=[];seen=set();streams={}
    for b in candidate:
        if b['noise_level']<=0:continue
        identity=key(b)
        if identity in seen or identity not in lookup:raise ValueError('Candidate image/repetition duplicated or absent from real reference')
        a=lookup[identity];image=identity[:2];stream=b['native_seed'],b['slot']
        if (a['native_seed'],a['slot'])!=stream or a['label']!=b['label'] or stream in streams.setdefault(image,set()):
            raise ValueError('Actual image/class/seed/replica stream mismatch')
        for r in (a,b):
            p=r['physical_native_path']
            if (p['seed']!=r['native_seed'] or p['slot']!=r['slot'] or p['batch']!=r['batch']
                    or p['version']!=1 or r['expected_slot']!=r['slot']):raise ValueError('Saved physical native identity differs')
        streams[image].add(stream);seen.add(identity);paired.append((a,b))
    if not streams or set(map(len,streams.values()))!={5}:raise ValueError('This explicitly partial audit requires exactly five observed paths per image')
    return paired


def audit(human_root,reference,candidate_jobs,candidate_state,candidate_proof,task,output):
    human_root,reference,candidate_jobs,candidate_state,candidate_proof,output=map(Path,(human_root,reference,candidate_jobs,candidate_state,candidate_proof,output))
    if output.exists():raise FileExistsError('Keep each diagnostic immutable')
    full,entry,human,refrows=checked_inputs(human_root,reference,task)
    manifest=read(candidate_jobs);proof=read(candidate_proof);job=next(j for j in manifest['jobs'] if j['tasks']==[task]);native=next(j for j in proof['jobs'] if j['task']==task)
    if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(candidate_jobs) or sha(native['endpoint_path'])!=native['endpoint_sha256']:
        raise ValueError('Unchanged independently verified candidate required')
    supplied=job['native_plan'];left=entry['locked_candidate'];right=supplied['candidates'][0]
    setting=supplied['batches'][0]['setting']
    if any(left[k]!=setting[k] for k in ('gain','contrast','window_ms','mapping_sha256')):
        raise ValueError('Cannot attribute the comparison to intrinsic parameters: sensory mapping or input settings differ')
    if ExtendedCircuit.from_dict(left['circuit'])!=ExtendedCircuit():raise ValueError('Actual original Wang reference required')
    candidate=[r for r in read_endpoints(native['endpoint_path']) if r['noise_level']>0]
    paired=paired_partial(refrows,candidate);k=int(task[0]);sources={b['source_id'] for _,b in paired}
    if len(paired)!=250*k or Counter({b['source_id']:b['label'] for _,b in paired}.values())!={c:10 for c in range(k)}:
        raise ValueError('All ten selected sources per class and their five noisy images required')
    roots={job['kernel_slug']:(job,candidate_state.parent)}
    for binding in full['inputs']:
        root=Path(binding['proof']).parent.parent;p=ROOT/'dist/kaggle_parallel_vision'/root.name/'jobs_manifest.json'
        for j in read(p)['jobs']:roots[j['kernel_slug']]=(j,root)
    @lru_cache(maxsize=None)
    def inventory(ref):
        j,root=roots[ref];return Inventory(root/'artifact_inventory'/(j['job']+'.json'),j,read(root/'deployment.json')['jobs'][j['job']],root)
    @lru_cache(maxsize=None)
    def batch(ref,index):
        inv=inventory(ref);prefix=f'human_outputs/batches/batch_{index:04d}/';meta=inv.json(prefix+'batch.json')
        for name in ('activity.npz','readout.npz'):inv.bound(prefix+name,meta['artifacts'][name])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:e=a['input_evidence'];gain=a['gain_hz']
        with np.load(inv.get(prefix+'readout.npz'),allow_pickle=False) as a:
            values={f:a['h25_'+f] for f in ('choice','tie','timeout')}
        return e,gain,values
    choices=[];ties=[];input_exact=True;maximum_difference=0.
    for a,b in paired:
        ra,rb=a['physical_native_path'],b['physical_native_path'];ea,ga,oa=batch(ra['ref'],a['batch']);eb,gb,ob=batch(rb['ref'],b['batch'])
        delta=float(np.max(np.abs(ea[a['slot']]-eb[b['slot']])));maximum_difference=max(maximum_difference,delta)
        exact=np.array_equal(ea[a['slot']],eb[b['slot']]) and np.array_equal(ga,gb);input_exact=input_exact and exact
        if not exact:raise ValueError('Actual saved sensory inputs are not byte-value identical; a pure intrinsic attribution is not established')
        choices.append([oa['choice'][a['slot']],ob['choice'][b['slot']]]);ties.append([oa['tie'][a['slot']],ob['tie'][b['slot']]])
    h=[r for r in human if r['source_id'] in sources];rows=[b for _,b in paired]
    scores,records=fold_choice_scores(h,rows,np.array(choices,dtype=np.int16).T,np.array(ties,bool).T,k,{kind:folds(h,kind) for kind in ('source','subject')})
    result=dict(schema='diagnostic_partial_paired_intrinsic_choice_v1',task=task,status='verified_diagnostic',
        reference_choice_cv=float(scores[0]),candidate_choice_cv=float(scores[1]),delta_candidate_minus_reference=float(scores[1]-scores[0]),
        fixed_readout=dict(rule='historical_simultaneous_threshold_policy',threshold_hz=25.,gate_fraction=0.,causal_window_ms=50.),
        actual_identical_input_values=input_exact,maximum_input_difference=maximum_difference,actual_paired_native_paths=len(paired),
        observed_paths_per_image=5,covered_human_trials=len(h),subjects=20,folds=records,
        changed_circuit={p:[left['circuit'][p],right['circuit'][p]] for p in ExtendedCircuit.__dataclass_fields__ if left['circuit'][p]!=right['circuit'][p]},
        reference_proof_sha256=sha(reference),candidate_proof_sha256=sha(candidate_proof),new_neural_trials=0,
        time_or_confidence_fit=False,full_human_fit_acceptance_met=False,goal_achieved=False,
        interpretation='Pure intrinsic paired choice diagnostic under one identical historical readout; partial native coverage cannot replace R10 confirmation. No alternative readout was selected by this audit.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','reference','candidate-jobs','candidate-state','candidate-proof','task','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();v=audit(a.human_root,a.reference,a.candidate_jobs,a.candidate_state,a.candidate_proof,a.task,a.output)
    print(json.dumps({key:v[key] for key in ('status','reference_choice_cv','candidate_choice_cv','actual_paired_native_paths','changed_circuit')}))
