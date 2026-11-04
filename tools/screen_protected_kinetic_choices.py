"""Original ownTRAIN choice guards for the exact protected-head N120 pilot.

Never fit observers, score outer-held people/images or turn nominal controls
into human evidence. The same cached405 baseline paths are paired to the new
405 actual paths; neither interpolation nor synthetic neural repeats are used.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.protected_kinetic_api import read,sha,bind,BASE
from tools.screen_nmda_charge_choices import own_rows,rows_for
from tools.kaggle_parallel_vision import write_json
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.population_gain_fit import metrics,objective,GUARDS

POLICY=ROOT/'research/PROTECTED_KINETIC_IMAGE_CHOICE_POLICY_20261104_v30.json'
REG=ROOT/'research/PROTECTED_KINETIC_CHOICE_EXECUTION_20261104_v30.json'


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered artifact changed')
    return read(spec['path'])


def readiness(candidate,reference,controls):
    if set(candidate)!=set(GUARDS) or set(reference)!=set(GUARDS):raise ValueError('All five original choice guards required')
    if not all(np.isfinite(v) for a in (candidate,reference) for v in a.values()):raise ValueError('Invalid choice metrics are not scores')
    guards={n:candidate[n]<=reference[n]+1e-12 for n in GUARDS}
    return dict(guards=guards,eligible_for_matched_observers=bool(controls and all(guards.values())))


def register():
    if REG.exists():raise FileExistsError('Preserve prospective choice execution')
    execution=read(ROOT/'research/PROTECTED_KINETIC_IMAGE_EXECUTION_20261104_v30.json')
    policy=read(POLICY)
    if policy['guards']!=list(GUARDS) or policy['nonworse_tolerance']!=1e-12:raise ValueError('Original guard policy changed')
    sources=['tools/screen_protected_kinetic_choices.py','tools/review_protected_kinetic_choices.py',
             'tools/screen_nmda_charge_choices.py','tools/review_population_gain.py',
             'tools/review_native_aware_choices_repair01.py','behavioral/research/population_gain_fit.py',
             'behavioral/research/pooled_observation.py','behavioral/research/pooled_protocol.py','behavioral/pilot/observation.py']
    result=dict(schema='prospective_exact_protected_native_choice_screen_execution_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_new_image_choice_scoring',policy=bind(POLICY),jobs_manifest=execution['jobs_manifest'],
        paired_scope=policy['paired_scope'],protocol=policy['protocol'],source_sha256={n:sha(ROOT/n) for n in sources},
        scope='Only originalsource0ownTRAIN;135images/27sources/all20subjects and405actualpaths/model. Unchanged fullownTRAIN200HHmargins; class/noise/person/source-balanced histograms.',
        acceptance='Allfiveguards nonworse andeligibleactualnativecontrols beforematchedobservers. Unchangedchoicesmayadvance for a timing/confidence hypothesis; not fivepercentaccuracy targeting.',
        noimage='Noise-conditioned equal-trueclass humanresponse mean on this ownTRAIN support only; descriptive fitted frequency control,not independentvalidation or a neural result.',
        neural_uncertainty='Three paireddelete-one-repeat choice differences; conditional R3MCdiagnostic,not humanuncertainty or fulljointJ.',
        active_fits=0,new_neural_paths=0,new_observer_fits=0,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result


def inputs(bank_path):
    reg=read(REG);policy=bound(reg['policy']);scope=bound(reg['paired_scope'])['tasks']['3class'];protocol=bound(reg['protocol'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered behavioral implementation changed: '+n)
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Original25200observations changed')
    bank=read(bank_path)
    if (bank['status']!='verified' or bank['schema']!='verified_exact_protected_kinetic_image_R3_v30'
        or bank['jobs_manifest']!=reg['jobs_manifest'] or bank['native_data_paths']!=405 or len(bank['candidates'])!=1):
        raise ValueError('Complete independent exact405path native bank required')
    candidate=bank['candidates'][0]
    old=bound(scope['cached_native_bank'])
    reference=next(c for c in old['candidates'] if c['candidate']['id']=='incumbent-K3-source0-baseline')
    if bind(reference['endpoint_path'])!=scope['cached_reference_endpoints']:raise ValueError('Wrong cached protected reference')
    origin=bound(scope['original_capsule']);head=origin['contexts']['source_0']['mapping_sha256']
    if head!=scope['actual_output_head_sha256'] or head!=candidate['candidate']['mapping_sha256']:
        raise ValueError('Protected head alias or actual new head differs')
    rows={};streams={}
    for name,entry in [('reference',reference),('N120',candidate)]:
        rows[name],streams[name]=rows_for(entry,scope['image_indices'],'3class')
    if streams['reference']!=streams['N120']:raise ValueError('Not paired original physical slot/source/noise/seed')
    fold=protocol['tasks']['3class']['folds']['source'][0]
    original=own_rows(protocol['dataset']['trials_path'],'3class',fold)
    sources={p['source_id'] for p in scope['paired_paths']};pilot=[r for r in original if r['source_id'] in sources]
    if len(original)!=8400 or len(pilot)!=2700 or len(sources)!=27 or len({r['subject_id'] for r in pilot})!=20:
        raise ValueError('Original complete ownTRAIN/pilot cohort changed')
    controls=bool(candidate['readout_eligible'] and reference['readout_eligible'])
    return reg,scope,protocol,fold,original,pilot,rows,controls


def screen(bank_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every actual ownTRAIN screen')
    tick,cpu=time.monotonic(),time.process_time();reg,scope,protocol,fold,original,pilot,rows,controls=inputs(bank_path)
    target=make_target(pilot,3,norms=fold['norms']);human=target.matrix;margins=fold['human_human_margins'];models={}
    for name,paths in rows.items():
        matrix=make_native(paths,3).matrix
        models[name]=dict(response_matrix=matrix.tolist(),metrics=metrics(human,matrix,3),choice_loss=objective(human,matrix,3,margins),actual_native_paths=len(paths))
    noimage=np.repeat(human.reshape(5,3,5).mean(axis=1),3,axis=0)
    allowed=readiness(models['N120']['metrics'],models['reference']['metrics'],controls)
    leave=[]
    for repeat in (0,1,2):
        matrices={n:make_native([p for p in paths if p['repeat']!=repeat],3).matrix for n,paths in rows.items()}
        leave.append(objective(human,matrices['N120'],3,margins)-objective(human,matrices['reference'],3,margins))
    loss=models['reference']['choice_loss'];gain=1-models['N120']['choice_loss']/loss if loss>0 else 0.
    result=dict(schema='exact_protected_kinetic_source0_ownTRAIN_choice_screen_v30',status='TRAIN_choice_screen_complete',registration=bind(REG),policy=reg['policy'],native_bank=bind(bank_path),
        task='3class',context='source_0',actual_head=scope['actual_output_head_sha256'],image_indices=scope['image_indices'],pilot_source_ids=sorted({r['source_id'] for r in pilot}),
        original_TRAIN_rows=len(original),original_TRAIN_signature=training_signature(original),pilot_human_rows=len(pilot),pilot_TRAIN_signature=training_signature(pilot),
        human_response_matrix=human.tolist(),human_human_margins=margins,models=models,native_controls_eligible=controls,
        noimage=dict(response_matrix=noimage.tolist(),metrics=metrics(human,noimage,3),choice_loss=objective(human,noimage,3,margins),TRAIN_frequency_estimates=1),
        choice_loss_relative_improvement=gain,**allowed,
        paired_leave_one_repeat_choice_differences=leave,conditional_R3_choice_difference_variance=float(2/3*np.sum((np.asarray(leave)-np.mean(leave))**2)),
        new_numerical_optimizers=0,new_neural_paths=0,new_observer_fits=0,full_joint_J=None,held_human_outcomes_read=False,
        best_replaced=False,human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else screen(a.bank,a.output)
    print(json.dumps(dict(status=r['status'],eligible_for_matched_observers=r.get('eligible_for_matched_observers'))))
