"""Bounded, matched-readout human fitting of two actual intrinsic Wang circuits.

The primary contrast fixes the causal readout at25Hz,5Hz dominance and a0.5
availability gate for BOTH circuits. Only the common seven-parameter report
layer is fitted locally. This exploratory R3 bank cannot pass R10 acceptance.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,shutil,sys,time
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.screen_bank import run
from decision.extended import ExtendedCircuit

METRICS=('total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile')


def fixed_primary_rows(rows):
    selected=[r for r in rows if r['threshold_hz']==25. and r['readout_margin_hz']==5. and r['readout_gate_fraction']==.5]
    identities={r['setting']['physical_candidate_id'] for r in selected}
    if len(identities)!=2 or 'paired-original' not in identities:raise ValueError('Both actual circuits with the same primary readout required')
    return selected


def summarize(cases,limits):
    valid=[];expected={(kind,i) for kind in ('source','subject') for i in range(5)}
    for c in cases:
        if c.get('status')!='converged' or any(f['status']!='converged' for f in c['folds']):continue
        if len(c['folds'])!=10 or {(f['grouping'],f['fold']) for f in c['folds']}!=expected:
            raise ValueError('Ten distinct source/subject validation folds are required')
        for key in METRICS:
            actual=sum(f['validation'][key] for f in c['folds'])/10
            if not math.isclose(actual,c['aggregate'][key],rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('Aggregate score differs from actual retained fold validation')
        valid.append(c)
    grouped={}
    for c in valid:grouped.setdefault(c['setting']['physical_candidate_id'],[]).append(c)
    best={name:min(values,key=lambda c:c['aggregate']['total']) for name,values in grouped.items()}
    result=dict(status='complete' if len(best)==2 else 'incomplete_or_invalid_parameter_contrast',models=best,
                full_human_fit_acceptance_met=False,goal_achieved=False,native_paths_per_image=3,
                interpretation='Matched intrinsic comparison on an internal noisy search subset; not full-image ten-path confirmation or a new human population test.')
    if 'paired-original' in best and len(best)==2:
        original=best['paired-original'];name=next(n for n in best if n!='paired-original');candidate=best[name]
        if ExtendedCircuit.from_dict(original['setting']['circuit'])!=ExtendedCircuit():raise ValueError('Reference circuit is not actual original Wang')
        result.update(reference=original['aggregate'],candidate=candidate['aggregate'],candidate_id=name,
            delta_candidate_minus_original={m:candidate['aggregate'][m]-original['aggregate'][m] for m in METRICS},
            within_unchanged_human_bands={m:candidate['aggregate'][m]<=limits[m] for m in ('choice_jsd','time_quantile','confidence_quantile')},
            changed_circuit={p:[original['setting']['circuit'][p],candidate['setting']['circuit'][p]] for p in ExtendedCircuit.__dataclass_fields__
                             if original['setting']['circuit'][p]!=candidate['setting']['circuit'][p]})
    return result


def fit_task(human_root,bank_proof,task,output,benchmark,seconds=2700):
    human_root,bank_proof,output,benchmark=map(Path,(human_root,bank_proof,output,benchmark))
    if output.exists():raise FileExistsError('Keep each parameter comparison and failed attempts')
    proof=read(bank_proof)
    if proof['schema']!='verified_intrinsic_R3_dominance_bank_v1' or proof['status']!='verified' or proof['cohort_sha256']!=sha(human_root/'cohort.json'):
        raise ValueError('Unchanged all20 cohort and verified actual intrinsic R3 bank required')
    entry=next(e for e in proof['jobs'] if e['task']==task)
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Neural outcomes changed')
    selected=fixed_primary_rows(read_endpoints(entry['endpoint_path']));output.mkdir(parents=True)
    path=output/'primary_native_paths.jsonl'
    with path.open('x') as stream:
        for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    filtered=dict(proof,native_source_readout_bank=str(bank_proof.resolve()),native_source_readout_bank_sha256=sha(bank_proof),
                  primary_readout=dict(threshold_hz=25.,margin_hz=5.,gate_fraction=.5,causal_window_ms=50.))
    names={r['candidate'] for r in selected}
    filtered['jobs']=[dict(entry,endpoint_path=str(path.resolve()),endpoint_sha256=sha(path),derived_endpoint_rows=len(selected),
        threshold_eligibility={n:v for n,v in entry['threshold_eligibility'].items() if n in names})]
    primary=output/'primary_bank.json';write(primary,filtered);deadline=time.monotonic()+seconds
    for stage in ('coarse','refined'):
        folder=output/stage;folder.mkdir();shutil.copyfile(benchmark,folder/'human_benchmark.json')
        run(human_root,primary,task,folder,refine=stage=='refined',seconds=max(0,deadline-time.monotonic()),
            shortlist_from=None if stage=='coarse' else output/'coarse/comparison.json')
    refined=read(output/'refined/comparison.json');result=summarize(refined['cases'],read(benchmark)['thresholds_95'])
    result.update(schema='paired_intrinsic_R3_human_fit_v1',task=task,source_bank_sha256=sha(bank_proof),
                  primary_bank_sha256=sha(primary),cohort_sha256=sha(human_root/'cohort.json'),
                  benchmark_sha256=sha(benchmark),all20_subjects_in_internal_cv=True,
                  primary_readout=filtered['primary_readout'],refined_sha256=sha(output/'refined/comparison.json'))
    write(output/'result.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','bank-proof','task','output','benchmark'):p.add_argument('--'+name,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    if not 0<a.seconds<=2700:raise ValueError('At most45minutes per task')
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):
        v=fit_task(a.human_root,a.bank_proof,a.task,a.output,a.benchmark,a.seconds)
    print(json.dumps(dict(status=v['status'],full_human_fit_acceptance_met=False)))
