"""Audit image/time/confidence relations using saved, converged internal folds."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_native,make_target
from behavioral.research.calibration import score
from behavioral.research.selected_report import descriptive
from behavioral.research.validation_relationships import aggregate_images,relationships,human_split_reliability


def audit(human_root,fit_root,bank_proof,task,output,repetitions=200):
    human_root,fit_root,bank_proof,output=map(Path,(human_root,fit_root,bank_proof,output))
    if output.exists():raise FileExistsError('Keep post-selection relationship audits immutable')
    result=read(fit_root/'result.json');proof=read(bank_proof);cv=read(fit_root/'refined/comparison.json');k=int(task[0])
    if result['status']!='complete' or result['task']!=task or result['bank_sha256']!=sha(bank_proof) or proof['status']!='verified':raise ValueError('Converged verified selected model required')
    binding=cv['binding']
    for key,name in (('cohort_sha256','cohort.json'),('trials_sha256','trials.csv')):
        if binding[key]!=sha(human_root/name):raise ValueError('Human observations changed')
    for key,name in (('observation_sha256','behavioral/pilot/observation.py'),('calibration_sha256','behavioral/research/calibration.py')):
        if binding[key]!=sha(ROOT/name):raise ValueError('Saved fold numerical objective changed')
    entry=next(j for j in proof['jobs'] if j['task']==task)
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Native path identity differs')
    selected=result['selected'];cases=[c for c in cv['cases'] if c.get('status')=='converged' and c['setting']==selected['setting'] and c['threshold_hz']==selected['threshold_hz'] and c['confidence']==selected['confidence']]
    if len(cases)!=1 or cases[0]['aggregate']!=selected['aggregate']:raise ValueError('Exact selected converged CV case required')
    native=[r for r in read_endpoints(entry['endpoint_path']) if r['candidate']==selected['setting']['id'] and r['threshold_hz']==selected['threshold_hz'] and r['noise_level']>0 and r['phase']!='repeat_check']
    sources={r['source_id'] for r in native};human=[r for r in load_rows(human_root,task) if r['source_id'] in sources]
    records=[];images={kind:[] for kind in ('source','subject')};seen=set()
    for record in cases[0]['folds']:
        kind,number=record['grouping'],record['fold'];key=(kind,number)
        if key in seen or record['status']!='converged' or record['calibration']['status']!='converged':raise ValueError('Missing or duplicate converged held-out calibration')
        seen.add(key);mapping=binding['folds'][kind];field='source_id' if kind=='source' else 'subject_id'
        training=[r for r in human if mapping[r[field]]!=number];held=[r for r in human if mapping[r[field]]==number]
        neural=[r for r in native if mapping[r['source_id']]==number] if kind=='source' else native
        target=make_target(held,k,make_target(training,k).norms);n=make_native(neural,k);current=score(target,n,record['calibration'])
        for metric,value in record['validation'].items():
            if isinstance(value,(int,float)) and abs(current[metric]-value)>1e-9:raise ValueError('Reconstructed held-out loss differs from saved CV')
        diagnostic,_=descriptive(held,n,record['calibration']);images[kind].extend(diagnostic['images'])
        records.append(dict(grouping=kind,fold=number,human_trials=len(held),native_paths=len(neural),relationships=diagnostic['relationships']))
    if seen!={(kind,n) for kind in ('source','subject') for n in range(5)}:raise ValueError('Ten held-out calibrations required')
    summaries={kind:aggregate_images(rows) for kind,rows in images.items()};reliability=human_split_reliability(human,repetitions)
    output.mkdir(parents=True);payload=dict(schema='selected_internal_relationship_audit_v1',status='complete',task=task,selected=selected,
        native_paths=len(native),human_trials=len(human),human_subjects=20,independent_final_test=False,nested_circuit_selection=False,
        scope='Observation parameters are held out per fold; circuit was selected using these same folds. Reliability is descriptive, not a new pre-search success threshold.',
        binding=dict(cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),native_bank_sha256=sha(bank_proof),
            selected_fit_sha256=sha(fit_root/'result.json'),refined_cv_sha256=sha(fit_root/'refined/comparison.json'),audit_code_sha256=sha(__file__),relationship_code_sha256=sha(ROOT/'behavioral/research/validation_relationships.py')),
        folds=records,relationships={kind:relationships(rows) for kind,rows in summaries.items()},human_image_reliability=reliability,
        no_fabricated_missing_reports=True,sobol_points_and_subject_folds_are_not_neural_repeats=True)
    for kind,rows in summaries.items():write(output/(kind+'_images.json'),rows)
    write(output/'comparison.json',payload);return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','fit-root','bank-proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--repetitions',type=int,default=200);a=p.parse_args()
    r=audit(a.human_root,a.fit_root,a.bank_proof,a.task,a.output,a.repetitions);print(json.dumps(dict(status=r['status'],task=a.task,relationships=r['relationships'])))
