"""Prospective control-qualified input/intrinsic image search, without outcomes.

The two coordinates are chosen only by feasibility and fixed grid geometry.
Each coordinate is crossed with the already registered gains8/16. The same
coordinates, gains, source order and native streams apply to both frozen SNN
cases. This does not select a global SNN, human calibration or TEST winner.
"""
from __future__ import annotations
from copy import deepcopy
import math
from behavioral.pilot.common import fingerprint,THRESHOLDS
from behavioral.research.connector_plan import make_plan as connector_plan
from decision.extended import ExtendedCircuit

STAGE='case_control_feasible_image_search'
ALGORITHM='two_control_feasible_maximin_grid_coordinates_v1'
W_PLUS=(1.5,1.6,1.7,1.8)
INHIBITION=(.9,1.,1.1,1.2)
GAINS=(8.,16.)
WITNESS_THRESHOLDS=(10.,20.,30.,40.)
ALREADY_IMAGE_TESTED=((1.6,1.),(1.6,1.2))


def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def checked_grid(control_candidates):
    """Bind physical values in actual registered dictionaries; never parse IDs."""
    rows=list(control_candidates)
    expected={(wp,ih) for wp in W_PLUS for ih in INHIBITION}
    coordinates=[]
    if (len(rows)!=16 or any(not isinstance(c.get('id'),str) or not c['id'] for c in rows)
            or len({c['id'] for c in rows})!=16):
        raise ValueError('Complete sixteen-point registered control grid required')
    for candidate in rows:
        p=ExtendedCircuit.from_dict(candidate['circuit'])
        pair=p.w_plus,p.inhibition_scale
        if (pair not in expected or candidate.get('evidence_case')!='causal-kernel'
                or candidate.get('gain')!=8. or candidate.get('contrast')!=1.
                or candidate.get('window_ms')!=1000.
                or p.to_dict()!=ExtendedCircuit(w_plus=pair[0],inhibition_scale=pair[1]).to_dict()):
            raise ValueError('Only the registered control grid and fixed original other parameters allowed')
        coordinates.append(pair)
    if len(set(coordinates))!=16:raise ValueError('Duplicate or absent actual intrinsic coordinates')
    return rows


def select_coordinates(control_summary,task,control_candidates,*,count=2):
    """Return a deterministic geometry shortlist after independent control gates.

    Some historical collectors call their background-only flag
    threshold_eligibility; others combine it with preferred responsiveness.
    Neither interpretation selects a point here: both gates are recomputed
    independently from their count/statistic fields, then intersected.
    """
    if task not in ('3class','4class') or type(count) is not int or count!=2:
        raise ValueError('Explicit task and the prespecified two-coordinate shortlist required')
    k=int(task[0]);summary=control_summary;grid=checked_grid(control_candidates)
    if (summary.get('status')!='verified' or summary.get('task')!=task or summary.get('version')!=1
            or summary.get('errors')!=[] or summary.get('verified_batches')!=32
            or summary.get('native_trials')!=640 or summary.get('image_trials')!=0
            or summary.get('human_fitting_allowed') is not False):
        raise ValueError('Complete independently verified640-path control source required')
    background=summary['background_crossings'];preferred=summary['preferred_controls'];reported=summary['threshold_eligibility']
    ids={c['id'] for c in grid};thresholds={str(h) for h in THRESHOLDS}
    if any(set(values)!=ids for values in (background,preferred,reported)):
        raise ValueError('All registered physical control IDs must be present')
    eligible=[];witnesses={};expected_preferred=20-20//(k+1)
    for candidate in grid:
        name=candidate['id'];qualifying=[]
        if any(set(values[name])!=thresholds for values in (background,preferred,reported)):
            raise ValueError('All seven actual threshold control diagnostics required')
        for h in THRESHOLDS:
            key=str(h);n=background[name][key];response=preferred[name][key]
            if type(n) is not int or not 0<=n<=20 or type(reported[name][key]) is not bool:
                raise ValueError('Actual background counts and diagnostic flag types required')
            recall=response['recall'];unique=response['unique_fraction'];accuracy=response['preferred_accuracy']
            if (response['n']!=expected_preferred or len(recall)!=k or
                    any(not _finite(v) or not 0<=v<=1 for v in [unique,accuracy,*recall])
                    or accuracy>unique+1e-12 or abs(sum(recall)/k-accuracy)>1e-12):
                raise ValueError('Balanced preferred-control statistics changed')
            background_ok=n<=1
            preferred_ok=unique>=.5 and accuracy>1/k and all(v>0 for v in recall)
            if type(response['eligible']) is not bool or response['eligible']!=preferred_ok:
                raise ValueError('Preferred responsiveness flag differs from actual class statistics')
            if h in WITNESS_THRESHOLDS and background_ok and preferred_ok:qualifying.append(h)
        pair=tuple(candidate['circuit'][p] for p in ('w_plus','inhibition_scale'))
        witnesses[name]=dict(coordinate=list(pair),qualifying_thresholds_hz=qualifying,
            background_gate='at most1/20 crossings',preferred_gate='unique>=.5, accuracy>chance, every class recall>0',
            reported_threshold_eligibility_semantics_not_assumed=True,
            excluded_as_already_image_tested=pair in ALREADY_IMAGE_TESTED)
        if qualifying and pair not in ALREADY_IMAGE_TESTED:eligible.append(candidate)
    # Integer grid coordinates avoid float-dependent geometry ties. The prior
    # default is an anchor, not a newly nominated setting. Farthest-first picks
    # spread, never the largest control accuracy or an image/human score.
    position=lambda c:(W_PLUS.index(c['circuit']['w_plus']),INHIBITION.index(c['circuit']['inhibition_scale']))
    anchor=(W_PLUS.index(1.6),INHIBITION.index(1.));anchors=[anchor];remaining=list(eligible);selected=[]
    while remaining and len(selected)<count:
        def order(candidate):
            p=position(candidate)
            distance=min(sum((p[i]-a[i])**2 for i in (0,1)) for a in anchors)
            near=sum(abs(p[i]-anchor[i]) for i in (0,1))
            return -distance,near,candidate['circuit']['w_plus'],candidate['circuit']['inhibition_scale'],candidate['id']
        chosen=min(remaining,key=order);selected.append(chosen);anchors.append(position(chosen));remaining.remove(chosen)
    if not selected:raise ValueError('No untested control-feasible intrinsic coordinate; do not relax gates or launch image jobs')
    return dict(schema='control_feasible_intrinsic_coordinate_selection_v1',algorithm=ALGORITHM,task=task,
        requested_coordinates=2,selected_coordinates=[dict(control_candidate_id=c['id'],
            w_plus=c['circuit']['w_plus'],inhibition_scale=c['circuit']['inhibition_scale'],
            circuit=deepcopy(c['circuit']),qualifying_thresholds_hz=witnesses[c['id']]['qualifying_thresholds_hz']) for c in selected],
        all_control_witnesses=witnesses,control_summary_sha256=fingerprint(summary),
        control_candidates_sha256=fingerprint(grid),human_outcomes_used=False,image_scores_used=False,
        additional_intrinsic_coordinate_values=0,current_global_intrinsic_coordinate_union=17,
        maximum_global_intrinsic_coordinate_union=24,
        later_readout_control_eligibility_required=True,
        selection_scope='Technical feasibility then prespecified grid geometry only; SNN/circuit/readout choice remains inside human folds')


def candidates(control_summary,task,control_candidates):
    selection=select_coordinates(control_summary,task,control_candidates)
    return [dict(id=f"ctrlimg-wp{point['w_plus']:g}-inh{point['inhibition_scale']:g}-g{gain:g}",
        evidence_case='causal-kernel',gain=gain,contrast=1.,window_ms=1000.,circuit=deepcopy(point['circuit']),
        control_coordinate_id=point['control_candidate_id'],
        proposal='Verified control feasibility + prespecified geometry, crossed with registered gains8/16; no image/human score selection')
        for point in selection['selected_coordinates'] for gain in GAINS]


def make_plan(capsule,task,control_summary,control_candidates):
    if task not in ('3class','4class') or len(capsule.classes)!=int(task[0]):raise ValueError('Explicit matching frozen capsule/task required')
    selection=select_coordinates(control_summary,task,control_candidates);settings=candidates(control_summary,task,control_candidates)
    plan=connector_plan(capsule,task,settings,sources_per_class=10)
    plan.pop('plan_sha256');plan['stage']=STAGE;plan['coordinate_selection']=selection
    nsettings=len(settings);k=int(task[0]);expected_batches=12*nsettings
    if len(plan['batches'])!=expected_batches:raise ValueError('Noise-separated source-slot plan must retain12batches per setting')
    # Pair the exact source/slot/RNG identities across every coordinate/gain.
    identities=[b['items'] for b in plan['batches'][:12]]
    if any([b['items'] for b in plan['batches'][i:i+12]]!=identities for i in range(0,len(plan['batches']),12)):
        raise ValueError('Competing intrinsic/gain settings changed native source-slot placement')
    plan.update(parameter_order=['w_plus','inhibition_scale','gain'],
        fixed_input=dict(contrast=1.,window_ms=1000.),fixed_neural=dict(neurons_per_replica=2000,batch_size=20,dt_ms=.1,
            duration_ms=3000.,stimulus_on_ms=50.,method='euler',dtype='float64'),
        coverage=dict(scope='internal_control_feasible_joint_input_intrinsic_screen',full_evaluation=False,
            sources_per_class=10,noisy_images_per_setting=50*k,background_paths_per_setting=20,
            rotating_control_paths_per_setting=20,settings=nsettings,coordinates=nsettings//2,
            gain_multipliers=list(GAINS),native_repeats_per_image=1,image_trials=nsettings*50*k,
            native_control_paths=nsettings*40,native_paths=nsettings*(50*k+40),
            padded_slots=20*expected_batches-nsettings*(50*k+40)),
        human_fitting_allowed_only_locally_after_native_verification=True,
        full_human_fit_acceptance_met=False,
        selection_scope='No image or human scores select coordinates/gains. Frozen SNN case, intrinsic/input setting and readout are compared only inside human TRAIN folds.',
        native_random_policy='Native seed1729; identical source/noise/slot order across cases, intrinsic coordinates and gains. Different models are paired streams, not extra independent repetitions.')
    plan['plan_sha256']=fingerprint(plan)
    return plan
