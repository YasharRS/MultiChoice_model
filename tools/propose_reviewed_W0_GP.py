"""One unchanged constrained-GP step after the required native bottleneck review.

This prospective exception permits one R1 measurement, not a reset of the
two-round plateau. The unqualified R3 request and all actual costs stay intact.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import propose_post_R3_intrinsic_GP as previous
import numpy as np
core=previous.core
pin,read,checked,require=previous.pin,previous.read,previous.checked,previous.require


def bottleneck_clearance(state,envelope,actual,diagnostic,noise):
    require(state['plateau_rounds']==2,'The measured plateau must be retained, not reset')
    require(envelope['kind']=='paired_intrinsic_R3_confirmation' and len(envelope['points'])==1,
            'Only the preserved unsubmitted confirmation can be deferred')
    matches=[r for r in state['records'] if r['repeat_ids']==[0] and r['parameters']==envelope['points'][0]['parameters']]
    require(len(matches)==1 and matches[0]['point_guard_noninferiority'] is False,
            'A qualified R1 keeps its R3 priority')
    require(not any(r['repeat_ids']==[0,1,2] and r['parameters']==matches[0]['parameters'] for r in state['records']),
            'An actual completed R3 cannot be called unsubmitted')
    require(actual['status']=='passed' and actual['all_five_point_guards_passed'] is False
            and set(actual['failed_guards'])=={'choice_jsd','max_response_bias'}
            and actual['plateau_rounds']==2,'Exact independently reviewed failure is required')
    require(diagnostic['required_bottleneck_review'] is True and diagnostic['changed_images']==28
            and diagnostic['new_fit'] is False and diagnostic['new_neural_run'] is False,
            'Completed read-only input/timing localization is required')
    comparison=next(r for r in noise['new_GP_R1_guard_comparison'] if r['guard']=='max_response_bias')
    require(comparison['new_GP_R1_delta']==actual['guard_deltas']['max_response_bias']
            and comparison['delta_over_max_old_paired_SD']>1,
            'Do not label this bias increase as a near-noise R3 case')
    require(len([r for r in state['records'] if r['repeat_ids']==[0]])==7,
            'All seven actual native points, including the negative GP result, are required')
    return matches[0]


def run(registration_path):
    registration_path=Path(registration_path).resolve();reg=read(registration_path)
    require(reg['schema']==previous.SCHEMA and reg['authorized_local_proposal_only'] is True,
            'A prospective local proposal registration is required')
    require(reg['continuation_after_completed_bottleneck_review'] is True
            and reg['maximum_additional_actual_R1_points']==1,'One bounded reviewed continuation only')
    require(pin(__file__)['sha256']==reg['algorithm']['sha256'],'Registered source changed')
    for receipt in reg['source_pins']:
        require(pin(receipt['path'])['sha256']==receipt['sha256'],'Pinned original source changed')
    actual=checked(reg['independent_R1_review']);diagnostic=checked(reg['bottleneck_review'])
    noise_review=checked(reg['repeat_noise_review']);advance_before=checked(reg['actual_advance'])
    output=Path(reg['output']).resolve();require(not output.exists(),'Preserve every prior attempt')
    start,cpu=time.monotonic(),time.process_time()
    output.mkdir();(output/'prospective_registration.json').write_bytes(registration_path.read_bytes())
    lock_pin,lock,target,registry=core._read_lock(reg['bridge_lock']['path'])
    require(lock_pin['sha256']==reg['bridge_lock']['sha256'] and lock['task']=='4class'
            and lock['DT_offset_s']==reg['DT_offset_s'] and lock['DT_slope']==1.,'Frozen W0 head/clock changed')
    hp,state,collections=core._history(reg['history']['path'],lock_pin,lock,target,registry)
    require(hp['sha256']==reg['history']['sha256']==advance_before['actual_history']['sha256']
            ==actual['history']['sha256'],'Current measured history changed')
    require(state['next_request']==reg['deferred_request']==actual['generated_R3_request_not_launched'],
            'The exact unsubmitted R3 request must stay preserved')
    envelope_before=checked(reg['deferred_request'])
    prior_point=bottleneck_clearance(state,envelope_before,actual,diagnostic,noise_review)
    before=deepcopy(state);r1=[r for r in state['records'] if r['repeat_ids']==[0]]
    require(reg['pending_requests']==[] and len(registry['parameters'])==4,'No active or unknown W0 submission allowed')
    scores={r['key']:core.checked(r['score']) for r in r1}
    reference=next(r for r in r1 if not any(r['coordinates']));baseline=scores[reference['key']]
    observations=[core.bayes.observation_from_score(r,scores[r['key']],reference_score=baseline,
        accuracy_margin=target['margins']['accuracy'],is_reference=r is reference) for r in r1]
    obs_pin=core.write_new(output/'actual_R1_observations_private.json',observations)
    noise,provenance=core._R3_noise(lock,target,state,collections,output)
    noise_pin=core.write_new(output/'actual_R3_noise_provenance.json',dict(noise=noise,provenance=provenance))
    cache={};GP_start,GP_cpu=time.monotonic(),time.process_time()
    with previous.capture_posterior(core.bayes,cache):
        gp=core.bayes.propose(registry,observations,pending=[],r3_noise=noise,trust_radius=state['trust_radius'],
            seed=reg['seed'],candidate_count=64,mc_samples=256,length_scale=1.,max_seconds=reg['GP_watchdog_seconds'])
    GP_cost=dict(process_CPU_seconds=time.process_time()-GP_cpu,wall_seconds=time.monotonic()-GP_start)
    gp_pin=core.write_new(output/'GP_diagnostics.json',gp);cache_pin=None
    if cache:
        path=output/'GP_posterior_private.npz'
        with path.open('xb') as f:np.savez_compressed(f,**cache)
        cache_pin=pin(path)
    decision=dict(status=gp['status'],accepted=False,final_identity_locked=False,all_five_guards_required=True,
        objective='max(mean(abs(accuracy_signed_normalized)),mean(abs(DT_signed_normalized)))',
        DT_offset_s=lock['DT_offset_s'],DT_slope=1.,Bayesian_diagnostics=gp_pin,
        actual_R3_reviews=advance_before['decision']['actual_R3_reviews'],planning_policy=pin(registration_path),
        deferred_unsubmitted_request=reg['deferred_request'],deferred_point_guard_deltas=prior_point['guard_deltas'],
        required_bottleneck_review=reg['bottleneck_review'],observed_repeat_noise=reg['repeat_noise_review'],
        actual_history_preserved=True,plateau_rounds=state['plateau_rounds'],trust_radius=state['trust_radius'],
        predictions_are_not_results=True,one_fresh_R1_only=True,automatic_following_search=False)
    envelope=None
    if gp['proposal'] is not None:
        x=gp['proposal']['coordinates'];parameters=core._physical(registry,x)
        require(not any(r['parameters']==parameters for r in r1),'A measured point must not be rerun')
        envelope=core._request(lock_pin,lock,registry,[x],[0],kind='intrinsic_Bayesian_R1_step',diagnostics=dict(
            constrained_noisy_expected_improvement=gp['proposal']['constrained_noisy_expected_improvement'],
            posterior_mean_J=gp['proposal']['posterior_mean_J'],predictions_are_not_results=True,
            prospective_planning_policy=pin(registration_path)))
        decision['status']='intrinsic_Bayesian_R1_requires_actual_native_measurement'
    state['post_bottleneck_scheduling_policy']=dict(registration=pin(registration_path),
        deferred_unsubmitted_GP_R3_request=reg['deferred_request'],prior_actual_history=hp,
        plateau_not_reset=True,maximum_additional_actual_R1_points=1)
    advance=core._emit(output,lock_pin,state,envelope,decision,parent_history=hp)
    updated=checked(checked(advance)['actual_history']);previous.history_preserved(before,updated)
    require(read(reg['history']['path'])==before,'Prior history was mutated')
    report=dict(schema='reviewed_bottleneck_W0_GP_proposal_report_v1',status=decision['status'],
        registered_method=pin(registration_path),source=pin(__file__),created_at=datetime.now(timezone.utc).isoformat(),
        actual_advance=advance,parent_history=hp,actual_R1_observations=obs_pin,actual_R3_noise=noise_pin,
        posterior_cache=cache_pin,GP_diagnostics=gp_pin,actual_training_points=len(r1),R3_means_added_as_R1_points=0,
        past_records_rounds_costs_radius_plateau_unchanged=True,new_fits_of_human_observers_or_connector=0,
        new_native_runs=0,remote_operations=0,accepted=False,
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1,GP=GP_cost))
    receipt=core.write_new(output/'proposal_report.json',report)
    print(json.dumps(dict(report=receipt,advance=advance,proposal=gp['proposal'],cost=report['cost']),allow_nan=False))
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)

if __name__=='__main__':main()
