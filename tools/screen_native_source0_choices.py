"""Registered choice-first ownTRAIN screen of verified source_0 native banks.

No observer fit, held score, surrogate result, remote operation or promotion.
The whole-model/final-R10 criteria remain separate from these pilot guards.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.human_native_comparison import training_rows
from behavioral.research.pooled_observation import make_target
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.wang_bo_search import CONSTRAINTS
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Bound source changed')
    return read(s['path'])


def load_native(entry):
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Verified native endpoints changed')
    return read_native(entry['endpoint_path'])


def screen(registration,kind,bank,output):
    tick,cpu=time.monotonic(),time.process_time();registration,bank,output=map(lambda p:Path(p).resolve(),(registration,bank,output))
    if output.exists():raise FileExistsError('Preserve every scientific screen; no repeat of an unchanged result')
    reg=read(registration)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered screening source changed')
    spec=reg['branches'][kind];manifest=bound(spec['jobs']);native=read(bank)
    if (native['status']!='verified' or native['schema']!=spec['bank_schema'] or native['jobs_manifest_sha256']!=spec['jobs']['sha256']
            or native['collector_sha256']!=sha(ROOT/spec['collector']) or native['native_data_paths']!=spec['native_data_paths']
            or not all(j['status']=='verified' for j in native['jobs'])):raise ValueError('Full independently verified actual native bank first')
    protocol=checked_protocol(reg['protocol']['path'])
    if bind(reg['protocol']['path'])!=reg['protocol']:raise ValueError('Original protocol changed')
    allhuman=read_rows(protocol['dataset']['trials_path']);reference=bound(reg['reference_native_bank']);cases=[]
    for job in manifest['jobs']:
        task=job['tasks'][0];k=int(task[0]);fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        humans=[r for r in allhuman if r['task']==task]
        if len(humans)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in humans})!=20:raise ValueError('All original people and observations must remain')
        full=training_rows(humans,fold,'source');ids=job['native_plan']['coverage']['image_indices']
        original=job['native_plan']['coverage']['candidate_owners'][job['native_plan']['candidates'][0]['id']][0]
        if fold['train_signature']!=original['original_ownTRAIN_signature']:raise ValueError('Foreign adaptive context')
        if kind=='visual_W0':
            e=next(e for e in reference['jobs'] if e['task']==task)
            ref=[r for r in load_native(e) if r['index'] in set(ids) and r['repeat'] in (0,1,2)]
            refspec=dict(path=e['endpoint_path'],sha256=e['endpoint_sha256']);refvalid=e['readout_eligible']
            arms=[e for e in native['candidates'] if e['task']==task]
        else:
            e=next(e for e in native['candidates'] if e['candidate']['id']==job['native_plan']['candidates'][0]['id'])
            ref=load_native(e);refspec=dict(path=e['endpoint_path'],sha256=e['endpoint_sha256']);refvalid=e['readout_eligible']
            arms=[a for a in native['candidates'] if a['candidate']['id']!=e['candidate']['id']]
        if len(ref)!=3*len(ids):raise ValueError('Reference must have the same actual R3 image support')
        sources={r['source_id'] for r in ref};train=[r for r in full if r['source_id'] in sources]
        if training_signature(train)!=original['pilot_TRAIN_signature'] or not sources.issubset(fold['train_ids']):raise ValueError('Pilot TRAIN membership/signature changed')
        target=make_target(train,k,norms=fold['norms']);human=target.matrix
        baseline=metrics(ref,k,human)
        physical={(r['index'],r['repeat']):r for r in ref}
        if len(physical)!=len(ref):raise ValueError('Duplicated actual reference repetition')
        for arm in arms:
            rows=load_native(arm)
            if len(rows)!=len(ref) or {(r['index'],r['repeat']) for r in rows}!=set(physical):raise ValueError('Reference/candidate support differs')
            for r in rows:
                old=physical[r['index'],r['repeat']]
                if any(r[n]!=old[n] for n in ('slot','source_id','label','noise_level','native_seed')):raise ValueError('Unpaired native random stream or stimulus')
            measured=metrics(rows,k,human);differences={n:measured[n]-baseline[n] for n in CONSTRAINTS}
            guards={n:bool(differences[n]<=1e-12) for n in CONSTRAINTS}
            eligible=bool(refvalid and arm['readout_eligible']);passed=eligible and all(guards.values())
            cases.append(dict(task=task,context='source_0',candidate=arm['candidate'],native_controls_eligible=eligible,
                reference_endpoint=refspec,candidate_endpoint=dict(path=arm['endpoint_path'],sha256=arm['endpoint_sha256']),
                image_indices=ids,pilot_source_ids=sorted(sources),native_paths_per_arm=len(rows),actual_repeats_per_image=3,
                original_ownTRAIN_signature=fold['train_signature'],pilot_TRAIN_signature=training_signature(train),human_TRAIN_rows=len(train),
                reference_metrics=baseline,candidate_metrics=measured,differences=differences,choice_guards=guards,
                metrics_diagnostic_only_if_native_controls_invalid=not eligible,
                eligible_for_matched_TRAIN_observer_calibration=passed,
                status='choiceguards_passed_observer_not_run' if passed else 'choiceguard_failed_no_observer_fit' if eligible else 'ineligible_native_controls_no_observer_fit',
                original_human_human_margins=fold['human_human_margins'],held_human_outcomes_used=False))
    if len(cases)!=spec['candidate_comparisons']:raise ValueError('Every registered candidate comparison must be present')
    report=dict(schema='native_source0_choice_first_TRAIN_screen_v29',status='screened_not_independently_reviewed',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=bind(registration),branch=kind,jobs=spec['jobs'],native_bank=bind(bank),protocol=reg['protocol'],cases=cases,
        candidates_passing_choiceguards=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in cases),
        physical_validation_required=True,whole_pipeline_or_final_R10_promotion=False,observer_fits=0,new_native_paths=0,
        all_original_observations_retained=True,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    output.mkdir(parents=True);write_json(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--branch',choices=('visual_W0','protected_incumbent'),required=True)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=screen(a.registration,a.branch,a.bank,a.output);print(json.dumps(dict(status=r['status'],eligible=r['candidates_passing_choiceguards'],cases=len(r['cases']))))
