"""Actual native choice feasibility for three preregistered ownTRAIN points."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import time

from tools.screen_nmda_charge_choices import GUARDS,own_rows,rows_for,bound
from tools.seal_nmda_charge_image_review import read,meta,write_new
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy

ROOT=Path(__file__).resolve().parents[1]
REG=ROOT/'research/CLASS_MIX_NATIVE_STEP_CHOICE_POLICY_20261103_v29.json'


def register(jobs):
    from tools.build_class_mix_step_jobs import DESIGN
    write_new(REG,dict(schema='prospective_native_mix_step_choice_feasibility_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=meta(jobs),design=meta(DESIGN),
        protocol=read(DESIGN)['protocol'],source_sha256={n:meta(ROOT/n)['sha256'] for n in (
            'tools/screen_class_mix_step_native.py','tools/review_class_mix_step_native.py')},
        choice_guards=list(GUARDS),nonworse_tolerance=1e-12,
        scope='Exact source0 TRAIN200images/40sources/all5noises/20people and pairedR3; not held selection or a final single identity.',
        reporting='Only native/control/choice-feasible points proceed to equal-freedom matched reference/candidate M1/time reports. Originalv29J and endpoint margins unchanged. Infeasible points have no fictitious joint score.',
        primary_reference='Exact cached visualW0 referenceR0/1/2; previousM1 negative is a separate diagnostic anchor, not a new reference chosen after outcomes.',
        held_outcomes_used=False,goal_complete=False))


def inputs(registration,bank_path):
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=digest:raise ValueError('Prospective scoring source changed')
    if reg['choice_guards']!=list(GUARDS) or reg['nonworse_tolerance']!=1e-12:
        raise ValueError('Original choice acceptance changed')
    design=bound(reg['design']);jobs=bound(reg['jobs_manifest']);bank=read(bank_path)
    if (bank['schema']!='verified_class_mix_step_fixed_intrinsic_source0_R3_v29' or bank['status']!='verified'
            or bank['jobs_manifest']!=reg['jobs_manifest'] or bank['native_data_paths']!=1800
            or len(bank['jobs'])!=3 or any(j['status']!='verified' for j in bank['jobs'])
            or len(bank['candidates'])!=3):raise ValueError('Complete independently verified1800-path bank required')
    protocol=bound(reg['protocol']);ds=protocol['dataset']
    if meta(ds['trials_path'])['sha256']!=ds['trials_sha256']:raise ValueError('Original25200 human observations changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    if fold['train_signature']!=design['human_TRAIN_signature']:raise ValueError('Wrong ownTRAIN owner')
    full=own_rows(ds['trials_path'],'4class',fold);ids=design['image_indices']
    cached=bound(design['cached_K4_reference_R10_bank'])
    reference=next(j for j in cached['jobs'] if j['task']=='4class')
    rr,paired=rows_for(reference,ids,'4class');rows={'reference':rr};entries={'reference':reference}
    policy=jobs['jobs'][0]['decision_readout']
    if any(j['decision_readout']!=policy for j in jobs['jobs']):raise ValueError('Readout differs across native points')
    eligibility={};identities=set()
    for entry in bank['candidates']:
        name=entry['candidate']['id']
        if (name in identities or entry['task']!='4class' or entry['context']!='source_0'
                or entry['image_indices']!=ids or entry['native_paths']!=600
                or not entry['human_supervised_connector'] or not entry['connector_weights_changed']):
            raise ValueError('Wrong scope or duplicated native proposal')
        row,streams=rows_for(entry,ids,'4class')
        if streams!=paired:raise ValueError('Actual seed/slot/image streams are not paired')
        rows[name]=row;entries[name]=entry;identities.add(name)
        eligibility[name]=bool(entry['readout_eligible'] and reference['readout_eligible'])
    for arm in rows.values():
        for r in arm:require_row_policy(r,policy)
    sources={r['source_id'] for r in rr}
    if len(sources)!=40 or not sources.issubset(fold['train_ids']):raise ValueError('Held stimulus or incomplete support')
    train=[r for r in full if r['source_id'] in sources]
    if len(train)!=4000 or len({r['subject_id'] for r in train})!=20:
        raise ValueError('Every original pilot observation is required')
    sig=training_signature(train)
    if sig!=design['pilot_TRAIN_signature']:raise ValueError('Pilot TRAIN signature changed')
    scope=dict(task='4class',context='source_0',images=200,sources=40,human_rows=4000,
        people=20,native_repeats=3,pilot_TRAIN_signature=sig,original_ownTRAIN_signature=fold['train_signature'],
        image_indices=ids,native_controls_eligible=eligibility)
    return reg,bank,fold,train,rows,entries,scope


def screen(registration,bank_path,output):
    cpu,tick=time.process_time(),time.monotonic()
    reg,bank,fold,train,rows,entries,scope=inputs(registration,bank_path)
    target=make_target(train,4,norms=fold['norms'])
    values={name:metrics(rr,4,target.matrix) for name,rr in rows.items()}
    cases=[]
    for name in rows:
        if name=='reference':continue
        guards={g:values[name][g]<=values['reference'][g]+1e-12 for g in GUARDS}
        eligible=scope['native_controls_eligible'][name] and all(guards.values())
        cases.append(dict(id=name,candidate=entries[name]['candidate'],choice_metrics=values[name],
            choice_guards=guards,native_controls_eligible=scope['native_controls_eligible'][name],
            eligible_for_matched_TRAIN_observer_calibration=eligible,
            endpoint=meta(entries[name]['endpoint_path']),joint_objective=None))
    result=dict(schema='native_mix_step_ownTRAIN_choice_screen_v29',status='TRAIN_choice_screen_complete',
        registration=meta(registration),native_bank=meta(bank_path),scope=scope,cases=cases,
        reference_metrics=values['reference'],reference_endpoint=meta(entries['reference']['endpoint_path']),
        original_human_human_margins=fold['human_human_margins'],
        response_matrices={name:make_native(rr,4).matrix.tolist() for name,rr in rows.items()},
        human_response_matrix=target.matrix.tolist(),observer_fits=0,held_human_outcomes_read=False,
        best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_new(output,result)
    print(json.dumps(dict(status=result['status'],qualified=[c['id'] for c in cases if c['eligible_for_matched_TRAIN_observer_calibration']])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true')
    for name in ('jobs','registration','bank','output'):p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if a.register:register(a.jobs)
    else:screen(a.registration,a.bank,a.output)
