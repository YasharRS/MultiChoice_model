"""Audit source-held-out image patterns of a completed paired intrinsic fit.

No calibration, model selection or neural simulation occurs here. Each image
uses the saved calibration fitted without its source. R3 is search fidelity,
not confirmation; undefined time/confidence for missing choices stay undefined.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import fit_null,null_loss,neural_summary
from behavioral.research.calibration import score
from behavioral.research.selected_report import descriptive
from tools.benchmark_human_image_relations import matrices,rho,centered,FIELDS
from tools.audit_decision_readout_support import support
from tools.profile_parameter_screen_humans import same_protocol


def model_cv(fitted,fit_root,model):
    if fitted['schema']=='paired_intrinsic_R3_human_fit_v1':
        path=Path(fit_root)/'refined/comparison.json';expected=fitted['refined_sha256']
    elif fitted['schema']=='profiled_intrinsic_R3_predictive_fit_v1':
        path=Path(model['source_cv']['path']);expected=model['source_cv']['sha256']
    else:raise ValueError('Explicit matched or profiled intrinsic comparison required')
    if sha(path)!=expected:raise ValueError('Actual conditional CV source changed')
    value=read(path)
    if value.get('schema')!='pooled_neural_bank_cv_v1' or value.get('status')!='complete':raise ValueError('Completed conditional CV source required')
    selected=[c for c in value['cases'] if all(c[key]==model[key] for key in ('setting','threshold_hz','confidence','aggregate','folds'))]
    if len(selected)!=1:raise ValueError('Selected model differs from its retained actual CV case')
    return path,value


def check_r3(rows):
    counts=Counter();streams=defaultdict(set);repeats=defaultdict(set);paths=set()
    for row in rows:
        key=row['source_id'],float(row['noise_level']);p=row['physical_native_path']
        physical=p['ref'],p['version'],p['batch'],p['slot'],p['seed']
        if (row['phase']!='intrinsic_r3_search' or row['noise_level']<=0 or p['version']!=1 or p['seed']!=1729
                or p['slot']!=row['slot'] or row['expected_slot']!=row['slot'] or physical in paths):
            raise ValueError('Only distinct actual noisy R3 native paths are permitted')
        paths.add(physical);counts[key]+=1;streams[key].add((p['seed'],p['slot']));repeats[key].add(row['repeat'])
    if not counts or set(counts.values())!={3} or any(len(s)!=3 for s in streams.values()) or any(s!={0,1,2} for s in repeats.values()):
        raise ValueError('Every included image requires exactly three distinct native streams')


def fold_images(training_humans,held_humans,rows,calibration,k):
    if calibration.get('status')!='converged':raise ValueError('Only converged training-fold calibration can predict held-out sources')
    check_r3(rows)
    if {r['source_id'] for r in training_humans}&{r['source_id'] for r in held_humans}:
        raise ValueError('A source appears in both calibration and held-out humans')
    native=make_native(rows,k);target=make_target(held_humans,k,make_target(training_humans,k).norms)
    details,_=descriptive(held_humans,native,calibration)
    return details['images'],score(target,native,calibration)


def relationships(images):
    result={}
    for name in FIELDS:
        paired=[r for r in images if r['model'][name] is not None]
        h=np.array([r['human'][name] for r in paired]);m=np.array([r['model'][name] for r in paired])
        conditions=np.array([str((r['label'],r['noise_level'])) for r in paired])
        folds=np.array([r['fold'] for r in paired])
        result[name]=dict(images=len(paired),missing_images=len(images)-len(paired),overall=rho(h,m),
            within_class_noise=rho(centered(h,conditions),centered(m,conditions)),
            within_source_fold=rho(centered(h,folds),centered(m,folds)))
    return result


def audit(human_root,bank_path,fit_root,output):
    human_root,bank_path,fit_root,output=map(Path,(human_root,bank_path,fit_root,output))
    if output.exists():raise FileExistsError('Keep every image-pattern audit immutable')
    fitted=read(fit_root/'result.json');bank=read(bank_path)
    if (fitted.get('schema') not in ('paired_intrinsic_R3_human_fit_v1','profiled_intrinsic_R3_predictive_fit_v1') or fitted.get('status')!='complete'
            or fitted['source_bank_sha256']!=sha(bank_path)
            or bank.get('status')!='verified' or bank.get('schema')!='verified_intrinsic_R3_dominance_bank_v1'):
        raise ValueError('Complete converged paired fit and its exact verified neural bank required')
    cv_path,cv=model_cv(fitted,fit_root,next(iter(fitted['models'].values())))
    task=fitted['task'];k=int(task[0]);entry=bank['jobs'][0];binding=cv['binding']
    if binding['bank_sha256']!=sha(bank_path):raise ValueError('Conditional CV uses a different native bank')
    for key,name in [('cohort_sha256','cohort.json'),('trials_sha256','trials.csv')]:
        if binding[key]!=sha(human_root/name):raise ValueError('Human cohort or observations changed')
    for key,name in [('observation_sha256','behavioral/pilot/observation.py'),('calibration_sha256','behavioral/research/calibration.py')]:
        if binding[key]!=sha(ROOT/name):raise ValueError('Saved numerical calibration changed')
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Retained native responses changed')
    all_human=load_rows(human_root,task);endpoints=read_endpoints(entry['endpoint_path']);models={};nulls=[]
    maps=binding['folds'];sources=set(maps['source']);human=[r for r in all_human if r['source_id'] in sources]
    for kind,mapping in maps.items():
        field='source_id' if kind=='source' else 'subject_id'
        for fold in range(5):
            train=[r for r in human if mapping[r[field]]!=fold];held=[r for r in human if mapping[r[field]]==fold]
            values=null_loss(make_target(held,k,make_target(train,k).norms),fit_null(train))
            values['time_quantile']=(values['DT_quantile']+values['RT_quantile'])/2;nulls.append(values)
    metrics=('total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile')
    cv_sources={}
    for physical,case in fitted['models'].items():
        path,conditional=model_cv(fitted,fit_root,case);case_binding=conditional['binding'];same_protocol(binding,case_binding)
        cv_sources[physical]=dict(path=str(path.resolve()),sha256=sha(path))
        rows=[r for r in endpoints if r['candidate']==case['setting']['id'] and r['threshold_hz']==case['threshold_hz'] and r['noise_level']>0]
        check_r3(rows);images=[]
        records=[r for r in case['folds'] if r['grouping']=='source']
        if len(records)!=5 or {r['fold'] for r in records}!=set(range(5)):raise ValueError('Five actual held-out source folds required')
        for record in records:
            fold=record['fold'];train=[r for r in human if maps['source'][r['source_id']]!=fold]
            held=[r for r in human if maps['source'][r['source_id']]==fold]
            native=[r for r in rows if maps['source'][r['source_id']]==fold]
            identity=fingerprint(dict(binding=case_binding,candidate=case['setting']['id'],threshold=case['threshold_hz'],confidence=case['confidence'],kind='source',fold=fold,refine=True))
            if record['input_sha256']!=identity or record['status']!='converged':raise ValueError('Saved held-out fit identity differs')
            current,validation=fold_images(train,held,native,record['calibration'],k)
            if any(abs(validation[m]-record['validation'][m])>1e-9 for m in metrics):raise ValueError('Held-out score no longer reconstructs')
            images.extend(dict(r,fold=fold) for r in current)
        if len(images)!=len({(r['source_id'],r['noise_level']) for r in rows}):raise ValueError('An image was omitted or appeared in two held-out folds')
        models[physical]=dict(confidence=case['confidence'],setting=case['setting'],threshold_hz=case['threshold_hz'],
            cv=case['aggregate'],relationships=relationships(images),images=images,by_noise=neural_summary(rows,k),
            native_readout_support=support(rows,case['setting']['window_ms']*case['setting']['readout_gate_fraction']/1000,
                                           case['setting']['readout_margin_hz']),
            images_without_unique_choices=sum(not r['model']['unique'] for r in images))
    result=dict(schema='paired_intrinsic_R3_source_heldout_patterns_v1',status='complete',task=task,models=models,
        null_cv={m:float(np.mean([r[m] for r in nulls])) for m in metrics},
        source_bank_sha256=sha(bank_path),fit_result_sha256=sha(fit_root/'result.json'),model_cv_sources=cv_sources,
        source_comparison_schema=fitted['schema'],same_readout_for_both_circuits=fitted.get('same_readout_for_both_circuits',True),
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        new_neural_simulations=0,new_calibration_fits=0,human_fit_bands_changed=False,goal_achieved=False,
        native_repeats_per_image=3,sobol_points_are_not_neural_repeats=True,
        interpretation='All20 people; each source predicted with its held-out-fold calibration. Model/family/readout selection used the same internal CV, so this remains exploratory. Missing model time/confidence is not imputed. R3 is insufficient for full confirmation.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','bank-path','fit-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.human_root,a.bank_path,a.fit_root,a.output)
    print(json.dumps(dict(status=r['status'],task=r['task'],models={n:v['relationships'] for n,v in r['models'].items()})))
