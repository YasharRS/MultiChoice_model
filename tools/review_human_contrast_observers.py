"""Seal K3 contrast ownTRAIN calibrations and policy before any held scoring.

Old reference/c1 maps are reused, not fitted again. Native choice guards are
recomputed from pooled matrices independently of the producer's manual_choice.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from scipy.special import rel_entr
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.human_native_comparison import training_rows,native_rows
from tools.fit_human_bridge_native import binding
from tools.fit_human_contrast_cases import inputs
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.review_human_bridge_observers import check_calibration
from tools.kaggle_parallel_vision import write_json


def select_contrast(scores,*,tolerance=1e-12):
    """Scores contain valid primary calibrations only; c1 wins all score ties."""
    if 1.0 not in scores or any(not np.isfinite(v) for v in scores.values()):
        raise ValueError('Finite c1 baseline and valid candidate scores required')
    if any(c not in (1.,.5,.25) for c in scores):raise ValueError('Unregistered contrast')
    best=min(scores.values())
    tied=[c for c,v in scores.items() if v<=best+tolerance]
    return max(tied)


def choices(target,rows):
    native=make_native(rows,3)
    if target.groups!=native.groups:raise ValueError('TRAIN condition alignment changed')
    h,m=target.matrix,native.matrix;middle=.5*(h+m);labels=np.array([c[1] for c in target.groups])
    return dict(choice_jsd=float((.5*rel_entr(h,middle)+.5*rel_entr(m,middle)).sum(1).mean()/np.log(2)),
        accuracy_mae=float(np.abs(h[np.arange(len(h)),labels]-m[np.arange(len(m)),labels]).mean()))


def review(fits,output):
    started=time.monotonic();cpu=time.process_time();fits=Path(fits).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous independent TRAIN reviews')
    plan=read(fits/'plan.json');ledger=read(fits/'outer_ledger.json')
    if ledger['plan']!=binding(fits/'plan.json') or ledger['held_evaluation_performed']:
        raise ValueError('An immutable TRAIN-only fit bank is required')
    if binding(plan['registration']['path'])!=plan['registration']:raise ValueError('Registration changed')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound producer source changed')
    reg=read(plan['registration']['path']);reference,heads,cases=inputs(reg)
    protocol=checked_protocol(reg['protocol']['path']);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class']
    guard=read(reg['TRAIN_guard']['path']);guard_checks=[]
    for point in guard['candidates']:
        group,number=point['context'].split('_');fold=next(f for f in protocol['tasks']['3class']['folds'][group] if f['fold']==int(number))
        train=training_rows(human,fold,group);target=make_target(train,3,norms=fold['norms'])
        old=heads[point['context']];new=read_native(point['endpoint']['path']);original={r['index']:r for r in old}
        if len(new)!=540 or {r['index'] for r in new}!=set(original):raise ValueError('Incomplete native image coverage')
        for row in new:
            anchor=original[row['index']]
            if any(row[k]!=anchor[k] for k in ('slot','source_id','label','noise_level','native_seed','repeat','threshold_hz','readout_rule','readout_gate_fraction','readout_dwell_ms')):
                raise ValueError('Native paired stream/readout changed')
        values={'reference':choices(target,native_rows(reference,fold,group)),
            'head_c1':choices(target,native_rows(old,fold,group)),
            'candidate':choices(target,native_rows(new,fold,group))}
        for arm,metrics in values.items():
            for name,v in metrics.items():np.testing.assert_allclose(v,point[arm][name],rtol=0,atol=1e-12)
        a,b=values['candidate'],values['head_c1']
        passed=all(a[m]<=b[m]+1e-12 for m in a) and any(a[m]<b[m]-1e-12 for m in a)
        if passed!=point['choice_guard_passed']:raise ValueError('The registered native choice guard differs')
        guard_checks.append(dict(context=point['context'],contrast=point['contrast_fraction'],choice_guard_passed=passed))
    checked=[];invalid=[];results={}
    for key,case in cases.items():
        group,number=case['context'].split('_');fold=next(f for f in protocol['tasks']['3class']['folds'][group] if f['fold']==int(number))
        attempt=read(fits/key/'attempt.json');spec=attempt['TRAIN_result']
        if binding(spec['path'])!=spec or attempt['case']!=case:raise ValueError('Fit/case binding changed')
        fitted=read(spec['path']);train=training_rows(human,fold,group);neural=native_rows(read_native(case['endpoint']['path']),fold,group)
        if fitted['training_signature']!=fold['train_signature'] or fitted['held_evaluation_performed']:raise ValueError('OwnTRAIN scope changed')
        for c in fitted['calibrations']:
            if c['status']!='converged':invalid.append(dict(case=key,kind=c['kind'],status=c['status']));continue
            proof=check_calibration(train,neural,fold,c['calibration'])
            checked.append(dict(case=key,kind=c['kind'],TRAIN_result=spec,**proof))
        results[key]=fitted
    selection=[]
    for group in ('source','subject'):
        oldcases=read(Path(reg['baseline_observer_ledger']['path']).parent/group/'TRAIN_task.json')['contexts']
        for fold in protocol['tasks']['3class']['folds'][group]:
            name=group+'_'+str(fold['fold']);old=next(c for c in oldcases if c['name']==name)
            spec=old['models']['pipeline']['TRAIN_result']
            if binding(spec['path'])!=spec:raise ValueError('Prior c1 map changed')
            oldfit=read(spec['path']);primary=next(c for c in oldfit['calibrations'] if c['kind']=='parametric')
            if primary['status']!='converged':raise ValueError('Invalid c1 baseline')
            scores={1.:primary['calibration']['training']['total']};mapping={1.:spec}
            for key,case in cases.items():
                if case['context']!=name:continue
                c=next(c for c in results[key]['calibrations'] if c['kind']=='parametric')
                if c['status']=='converged':
                    scores[case['contrast_fraction']]=c['calibration']['training']['total']
                    mapping[case['contrast_fraction']]=binding(fits/key/'TRAIN_result.json')
            selected=select_contrast(scores)
            selection.append(dict(context=name,contrast_fraction=selected,TRAIN_joint_scores={str(k):v for k,v in scores.items()},
                TRAIN_result=mapping[selected],pipeline_uses_human_head=name in heads,
                same_contrast_for_both_confidence_families=True,held_outcomes_used=False))
    result=dict(schema='K3_contrast_observers_independent_TRAIN_verification_v1',status='verified' if not invalid else 'verified_available_invalid_preserved',
        plan=binding(fits/'plan.json'),observer_ledger=binding(fits/'outer_ledger.json'),registration=plan['registration'],
        baseline_TRAIN_review=reg['baseline_TRAIN_review'],checked=checked,invalid=invalid,choice_guard_checks=guard_checks,selection=selection,
        source_sha256=sha(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,
        prior_ledger=binding(fits/'outer_ledger.json'),all_prior_costs_retained=True,new_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    output.mkdir(parents=True);write_json(output/'TRAIN_verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=len(r['checked']),invalid=len(r['invalid']),selected=[(c['context'],c['contrast_fraction']) for c in r['selection']])))
