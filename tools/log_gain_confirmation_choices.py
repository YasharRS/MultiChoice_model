"""Prospective locked full-TRAIN/complement choice comparison, no observer fit.

All participants/source outcomes are restricted to original source0 ownTRAIN.
The complementary images are new for this gain choice, not for the previously
human-trained head. No unseen-head or independent-population claim is valid.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.log_gain_native_api import read,sha,bind,BASE,DESIGN
from tools.v30_native_behavior_inputs import bound,load_paths
from tools.screen_nmda_charge_choices import own_rows
from tools.kaggle_parallel_vision import write_json
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import training_signature
from behavioral.pilot.observation import make_native
from behavioral.research.population_gain_fit import objective,metrics,GUARDS

REG=ROOT/'research/LOG_GAIN_CONFIRMATION_CHOICE_POLICY_20261104_v30.json'


def register():
    if REG.exists():raise FileExistsError('Preserve prospective comparison policy')
    design=read(DESIGN);execution=read(ROOT/'research/LOG_GAIN_EXECUTION_20261104_v30.json')
    old=read(ROOT/'research/NATIVE_IMAGE_PARAMETER_AND_RECURRENCE_STUDY_20261104_v30_r02.json')
    pilot=read(design['policy']['path'])
    sources=['tools/assemble_log_gain_confirmation.py','tools/log_gain_confirmation_choices.py',
        'tools/review_log_gain_confirmation_choices.py','tools/check_log_gain_finite_paths.py',
        'tools/review_population_gain.py','tools/v30_native_behavior_inputs.py',
        'behavioral/research/population_gain_fit.py']
    result=dict(schema='prospective_locked_gain_fullTRAIN_choice_comparison_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(),status='registered_before_new_native_outcome_scoring',
        design=bind(DESIGN),jobs_manifest=execution['jobs_manifest'],protocol=design['protocol'],
        pilot_native_bank=pilot['native_bank'],reference_native_bank=old['cached_K3_ON_bank'],
        locked_draw_policy=design['locked_draw_policy'],prior_numeric_costs=bind(BASE/'log_gain_local_costs_02.json'),
        source_sha256={n:sha(ROOT/n) for n in sources},
        models=['reference','constant_mean','variable_gain'],primary='Exactly actualR3 paths/image in each model; variablegain uses fixed registered one-component draw per actualimage/repeat. No analytical mixture precision advantage in primary comparison.',
        secondary='Equal-mass full low/high marginal is descriptive,not new native paths or replacement primary. No new mass/seed/parameter search.',
        scopes=['full_420','complement_270'],source0_TRAIN_only=True,
        loss='Original .5*(JSD/originalTRAIN_HH_JSD+accuracyMAE/originalTRAIN_HH_accuracy),unchanged200human-human scale estimates.',
        choice_guards=list(GUARDS),nonworse_tolerance=1e-12,required_choice_loss_improvement=.05,
        eligibility='Completeeligible nativecontrols and all five original guards nonworse versus matchingreference in BOTH full420 and disjoint270 complement,with>=5%choice-loss gain in BOTH. No observer rescue. This is only matched-report/next-original-context readiness,not acceptance.',
        input_selection='Among eligible predefined hypotheses, minimum full420 ownTRAIN choice loss; reference preferred within1e-12;constantmean preferred exactties because it has no gain-mixture dependence. No selection using originalouterheld outcomes.',
        variance_claim='Assess variablegain against same arithmetic-mean constantgain20 in both scopes,allfiveguards and>=5%choicegain. Failure means no isolated evidence for variance,evenifvariablegain beats reference16.',
        noimage='One noise-conditioned response distribution learned on fullsource0ownTRAIN,averaged equally over trueclasses. Predictions have no image/class feature; used descriptively on both TRAIN scopes,not independentcomplement validation.',
        dimensions='All gainparameters are dimensionless multipliers. RateHz is generated with40Hzreference/frozencleanTRAINq95;decisionthreshold20Hz is a separate variable.',
        limits='R3limitedneuralMC;fixedhuman-trainedhead saw ownTRAIN subjects/images beforethisinputstudy;conditionaladaptiveinternal validation,not freshwholepipeline evaluation.270complement isnewforgainselection,notforheadtraining.',
        new_parameter_fits=0,new_observer_fits=0,held_evaluation_performed=False,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result


def qualification(scopes,model,controls=True,reference='reference'):
    checks={}
    for name,data in scopes.items():
        candidate,base=data['models'][model],data['models'][reference]
        guards={g:candidate['metrics'][g]<=base['metrics'][g]+1e-12 for g in GUARDS}
        loss=base['choice_loss'];gain=(loss-candidate['choice_loss'])/loss if loss>0 else 0.
        checks[name]=dict(choice_guards=guards,choice_loss_improvement=gain,
                          eligible=bool(controls and all(guards.values()) and gain>=.05))
    return dict(scopes=checks,eligible=bool(len(checks)==2 and all(r['eligible'] for r in checks.values())))


def inputs(bank_path):
    reg=read(REG)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Prospective comparison source changed: '+n)
    design=bound(reg['design']);manifest=bound(reg['jobs_manifest']);protocol=bound(reg['protocol']);bank=read(bank_path)
    if (bank['schema']!='verified_locked_log_gain_full_ownTRAIN_R3_union_v30' or bank['status']!='verified'
            or bank['registration']!=bind(REG) or bank['design']!=reg['design'] or not bank['readout_eligible']
            or bank['actual_paths_per_full_arm']!=1260 or bank['locked_alpha']!=1.):raise ValueError('Complete independently verified native union required')
    bound(bank['new_native_bank']);bound(bank['pilot_native_bank']);bound(bank['reference_native_bank'])
    fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Original human source rows changed')
    rows={};paired=None;ids=design['full_TRAIN_image_indices'];policy=manifest['jobs'][0]['decision_readout']
    for name in ['reference','constant_mean','variable_gain','low','high']:
        values,streams=load_paths(bank['endpoints'][name],ids,'3class',policy)
        if paired is not None and streams!=paired:raise ValueError('Same source/noise/physicalslot/seed support required')
        paired=streams;rows[name]=values
    train=own_rows(protocol['dataset']['trials_path'],'3class',fold)
    if len(train)!=8400 or {r['source_id'] for r in rows['reference']}!=set(fold['train_ids']):raise ValueError('All original8400ownTRAINhumanrows and84sources required')
    remaining=set(design['new_component_image_indices']);pilot=set(design['cached_pilot_image_indices'])
    comp={r['source_id'] for r in rows['reference'] if r['index'] in remaining}
    old={r['source_id'] for r in rows['reference'] if r['index'] in pilot}
    if comp&old or len(comp)!=54 or len(old)!=30:raise ValueError('Complement sources overlap oldpilot or split noise variants')
    return reg,design,protocol,fold,train,rows,comp


def screen(bank_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every terminal choice screen')
    cpu,tick=time.process_time(),time.monotonic();reg,design,protocol,fold,train,rows,comp=inputs(bank_path)
    target_all=make_target(train,3,norms=fold['norms']).matrix
    noiseonly=np.repeat(target_all.reshape(5,3,5).mean(1)[:,None,:],3,axis=1).reshape(15,5)
    scopes={};margins=fold['human_human_margins']
    for name,sources in [('full_420',set(fold['train_ids'])),('complement_270',comp)]:
        humans=[r for r in train if r['source_id'] in sources]
        h=make_target(humans,3,norms=fold['norms']).matrix
        models={}
        for model in reg['models']:
            subset=[r for r in rows[model] if r['source_id'] in sources];p=make_native(subset,3).matrix
            models[model]=dict(metrics=metrics(h,p,3),choice_loss=objective(h,p,3,margins),response_matrix=p.tolist(),actual_native_paths=len(subset))
        low=make_native([r for r in rows['low'] if r['source_id'] in sources],3).matrix
        high=make_native([r for r in rows['high'] if r['source_id'] in sources],3).matrix
        analytic=(low+high)/2
        scopes[name]=dict(human_rows=len(humans),sources=len(sources),human_response_matrix=h.tolist(),models=models,
            noimage=dict(response_matrix=noiseonly.tolist(),metrics=metrics(h,noiseonly,3),choice_loss=objective(h,noiseonly,3,margins),not_unseen_complement_validation=True),
            secondary_analytic_marginal=dict(response_matrix=analytic.tolist(),metrics=metrics(h,analytic,3),choice_loss=objective(h,analytic,3,margins),is_not_new_neural_trials=True))
    eligibility={name:qualification(scopes,name) for name in ('constant_mean','variable_gain')}
    eligible=[n for n,v in eligibility.items() if v['eligible']]
    selected=min(eligible,key=lambda n:(scopes['full_420']['models'][n]['choice_loss'],('constant_mean','variable_gain').index(n))) if eligible else 'reference'
    result=dict(schema='locked_log_gain_fullTRAIN_choice_screen_v30',status='TRAIN_choice_screen_complete',recorded_at=datetime.now(timezone.utc).isoformat(),
        policy=bind(REG),native_union=bind(bank_path),scopes=scopes,qualification=eligibility,selected_by_ownTRAIN=selected,
        variance_added_value=qualification(scopes,'variable_gain',reference='constant_mean'),
        eligible_for_matched_observers=selected!='reference',original_TRAIN_signature=training_signature(train),
        original_human_human_margins=margins,predeclared_draw_and_alpha_unchanged=True,
        new_parameter_fits=0,new_observer_fits=0,held_human_outcomes_read=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true')
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else screen(a.bank,a.output)
    print(json.dumps(dict(status=r['status'],selected=r.get('selected_by_ownTRAIN'))))
