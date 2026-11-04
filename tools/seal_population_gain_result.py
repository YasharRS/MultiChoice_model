"""Preserve native/fit/independent/MC evidence and the unchanged rejection."""
from datetime import datetime,timezone
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import BASE,read,bind,sha
from tools.kaggle_parallel_vision import write_json


def seal():
    work=ROOT.parent/'work/kaggle_parallel_vision/goal30-population-gain-20261104t141500z'
    path=ROOT/'research/POPULATION_COMMON_GAIN_RESULT_20261104_v30.json'
    if path.exists():raise FileExistsError('Preserve every scientific result closure')
    controller=read(work/'population_gain_controller.json');bank=read(work/'verified_population_01/comparison.json')
    producer_path=BASE/'population_gain_fit_01/outer_ledger.json';review_path=BASE/'population_gain_TRAIN_review_01.json'
    producer,review=read(producer_path),read(review_path)
    costs_path=BASE/'account_costs_after_population_gain_01.json';costs=read(costs_path)
    diagnostic_path=BASE/'population_mc_sensitivity_01.json';diagnostic=read(diagnostic_path)
    plots_path=BASE/'population_gain_plots_03/manifest.json';plots=read(plots_path)
    if (controller['status']!='population_gain_native_bank_verified' or bank['status']!='verified'
            or bank['native_data_paths']!=3150 or len(bank['jobs'])!=6
            or any(j['status']!='verified' for j in bank['jobs'])
            or review['status']!='verified' or review['producer']!=bind(producer_path)
            or review['ownTRAIN_fits_replayed']!=24 or producer['status']!='all_attempts_terminal'
            or costs['independent_published_rehash']['files']!=4929 or len(costs['additional_deduplicated_terminal_attempts'])!=6
            or diagnostic['status']!='diagnostic_complete_not_acceptance' or plots['review']!=bind(review_path)):
        raise ValueError('Complete independent native/source/choice/cost/MC evidence required')
    for spec in plots['files'].values():
        if bind(spec['path'])!=spec:raise ValueError('Reviewed figure changed')
    if any(s['eligible_for_native_confirmation_with_locked_weight'] for t in review['tasks'].values() for s in t['families'].values()):
        raise ValueError('A qualified candidate requires a new explicitly locked confirmation stage')
    nofit_path=BASE/'population_no_observer_fit_01.json'
    if nofit_path.exists():raise FileExistsError('Preserve original no-rescue decision')
    write_json(nofit_path,dict(status='no_new_observer_fit_failed_original_choice_guards',choice_review=bind(review_path),
        new_DT_RT_confidence_fits=0,reason='Both fixed-arithmetic-mean gain families fail original omission guard in K3; K4 also failsbias/minimumimprovement. Do not fit reporting maps to rescue failed nativechoices.',
        all_raw_neural_latency_and_gaps_preserved=True,original_endpoint_masks_unchanged=True,human_fit_accepted=False,goal_complete=False))
    result=dict(schema='sealed_mean_preserving_population_gain_review_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='reviewed_K3_partial_choice_bias_gain_but_omissions_failed_K4_no_qualification',
        native_bank=bind(work/'verified_population_01/comparison.json'),terminal_controller=bind(work/'population_gain_controller.json'),
        execution=bind(ROOT/'research/POPULATION_COMMON_GAIN_EXECUTION_20261104_v30.json'),
        fit_policy=producer['registration'],fit_ledger=bind(producer_path),independent_choice_review=bind(review_path),
        MC_precision_sensitivity=bind(diagnostic_path),account_costs=bind(costs_path),no_new_observer_decision=bind(nofit_path),
        plots=bind(plots_path),published_files=4929,published_bytes=costs['independent_published_rehash']['bytes'],
        new_actual_neural_paths=3150,reused_reference_actual_paths=1050,actual_R_per_component=3,
        weighted_marginals_are_not_new_neural_trajectories=True,tasks=review['tasks'],
        MC_auxiliary_summaries={t:v['summaries'] for t,v in diagnostic['tasks'].items()},
        local_costs=dict(actual_fit_process_seconds=producer['actual_process_seconds'],
            independent_review_process_seconds=review['actual_process_seconds'],
            auxiliary_MC_sensitivity_process_seconds=diagnostic['actual_process_seconds'],
            prior_local_costs_retained=producer['registration'],prior_GPU_costs=costs['prior_snapshot']),
        new_DT_RT_confidence_fits=0,protected_best_replaced=False,human_fit_accepted=False,goal_complete=False,
        interpretation=[
            'K3conditionalinnerCVchoice loss25.0/29.7percent lower;maxresponsebias9.16pp->6.23/3.57pp. Omissions0.67percent->0.89/3.14percent fail the original unchanged guard.',
            'K4bestconditionalchoicegain1.57percent is below5percent;bias andomissions alsofail. No fixed-meanfamily qualifies.',
            'R3percomponent mixture precision differs from R3reference. Offdiagonal Brier sensitivity remains favorable for all3nativepairings, but is not unbiased whole-pipeline validation or proof of persistence.',
            'Same source0TRAIN pilot,150/200images and3000/4000humanrows. K3head alreadyhumanouterTRAIN supervised; conditional calibration validation, not fresh whole-pipeline or originalouterheld validation.',
            'Mean-preserving population control is closed at its acceptance gate. Do not repeat unchanged negative settings or call the lower score a complete fit.'],
        visual_QA='Inspected PNG03:allaxes/legends/source-scope/MC/persistence/noacceptance caveats readable. Preserve plots01/02;03reservesfooter space.',
        next_priority='One specifically registered K3 positive-gain distribution control allowing arithmetic mean to rise while preserving logcenter; reuse actualconditionalpaths, keep alloriginalguards, account for referenceMCprecision before confirmation. First show the originalfixedmean omission-feasibility constraint; no automatic GPU launch or rerun of old settings.',
        fourclass_next='Current low-gain omission constraint and tinybenefit require a separate justified input/decision-readout diagnosis; do not force the K3 distribution onK4.')
    write_json(path,result)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261104_v30.json';runtime=read(runtime_path)
    if bind(runtime['protected_incumbents']['path'])!=runtime['protected_incumbents']:raise ValueError('Protected best changed')
    runtime.update(updated_at=result['recorded_at'],stage='population_gain_reviewed_partial_K3_gain_unqualified_omissions',
        current_finite_controllers=[],current_fitting_processes=[],current_wait=None,
        latest_population_gain_result=bind(path),latest_GPU_cost_ledger=bind(costs_path),
        new_native_paths=runtime.get('new_native_paths',0)+3150,
        current_goal_turn_classification='progress: all6nativejobs/4929files/3150newpaths preserved andindependently verified;24realconditionalTRAINweightfits independentlyreplayed;MCprecision sensitivity and plots reviewed. Bothtasks remainunaccepted;allfailedguards retained.',
        next_actions=[result['next_priority'],result['fourclass_next'],
            'Original25200observations/allendpoints/protocol_01/finalsingleidentityR10/modelrecovery/uncertainty/Wangcontribution requirements remain. No bad-choice confidence/time rescue.'])
    for row in runtime['current_new_GPU_jobs']:row['latest_exact_status']='COMPLETE'
    write_json(runtime_path,runtime)
    with (ROOT/'research/CODE_CHANGELOG.txt').open('a',encoding='utf-8',newline='') as stream:
        stream.write('\n2026-11-04 | All6persistentgain exactv1jobs complete;4929files/217926792bytes independentlyrehashed,3150newactualpaths plus1050cachedreferences,allCPU-CUDA/old-anchor/readback/nominalgates verified.24actualconditionalTRAINmixturefits independentlyreplayed. K3choice loss25.0/29.7percent lower,maxbias9.16->6.23/3.57pp,butomissions0.67->0.89/3.14percent fail;K4bestgain1.57percent,bias/omissions fail.0qualified,0newDT/RT/Cfits,bestunchanged. Stratification/R3MCprecision caveat registered;offdiagonalBriersensitivity favorable inall3repeatpairs,notnewacceptance/unbiasedwholepipelinevalidation. Numeric/local/GPUcosts retained;allcontrollers terminal,noactivefitters. Closedfixed-arithmeticmeanbranch;nextsinglequestion is whether modestmeanrelease can remove omissionconstraint without losingchoicebenefit,not repeatingtheoldnegative model.\n')
    return result


if __name__=='__main__':
    value=seal();print(json.dumps(dict(status=value['status'],files=value['published_files'],new_neural_paths=value['new_actual_neural_paths'],goal_complete=False)))
