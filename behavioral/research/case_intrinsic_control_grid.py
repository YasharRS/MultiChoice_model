"""Prespecified control-only feasibility search of the actual full Wang circuit.

The original twelve-point control study remains unchanged. This new grid varies
only w_plus/inhibition at fixed original defaults. Constant control rates use
the existing capsule interface but never read image evidence or human data.
"""
from copy import deepcopy
import math
from behavioral.pilot.common import fingerprint
from decision.extended import ExtendedCircuit

STAGE='case_intrinsic_feasibility'
PARAMETER_ORDER=('w_plus','inhibition_scale')
W_PLUS=(1.5,1.6,1.7,1.8)
INHIBITION=(.9,1.,1.1,1.2)


def candidates(case='causal-kernel'):
    return [dict(id=f'feas-wp{wp:g}-inh{ih:g}',evidence_case=case,gain=8.,contrast=1.,window_ms=1000.,
        circuit=ExtendedCircuit(w_plus=wp,inhibition_scale=ih).to_dict(),
        proposal='Prespecified technical grid, not selected using human or TEST outcomes')
        for wp in W_PLUS for ih in INHIBITION]


def point_accounting():
    previous=[ExtendedCircuit(),ExtendedCircuit(w_plus=1.4),ExtendedCircuit(inhibition_scale=1.2)]
    prior={fingerprint(p.to_dict()) for p in previous};grid={fingerprint(c['circuit']) for c in candidates()}
    return dict(previous_distinct=3,registered_grid_points=16,rechecked_points=len(grid&prior),
                new_unique_intrinsic_parameter_points=len(grid-prior),total_current_case_intrinsic_points=len(grid|prior),
                maximum_current_case_intrinsic_points=24,previous_points=[p.to_dict() for p in previous])


def make_plan(capsule,task,settings=None):
    if task not in ('3class','4class') or len(capsule.classes)!=int(task[0]):raise ValueError('Explicit matched task required')
    settings=candidates() if settings is None else list(settings)
    if settings!=candidates():raise ValueError('Exactly the sixteen prespecified control points required')
    if 'causal-kernel' not in capsule.cases or not math.isfinite(capsule.gain_hz('causal-kernel',8.)) or capsule.gain_hz('causal-kernel',8.)<=0:
        raise ValueError('Unchanged capsule mapping and positive control conversion required')
    k=int(task[0]);batches=[]
    for candidate in settings:
        ExtendedCircuit.from_dict(candidate['circuit'])
        setting=dict(candidate,mapping_sha256=capsule.cases['causal-kernel']['mapping_sha256'])
        blank=[dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)]
        rotating=[dict(control='equal' if s%(k+1)==0 else 'preferred',preferred=s%(k+1)-1,
            source_id=f'control/{s%(k+1)-1}',label=-1,noise_level=0.,repeat=s//(k+1)) for s in range(20)]
        for phase,items in [('background_control',blank),('rotating_control',rotating)]:
            batches.append(dict(index=len(batches),phase=phase,items=items,setting=deepcopy(setting)))
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage=STAGE,seed=1729,batch_size=20,batches=batches,
        candidates=settings,sources=[],sources_per_class=0,human_outcomes_included=False,independent_final_test=False,
        sensory_kind='prepared_evidence_capsule',parameter_order=list(PARAMETER_ORDER),search_bounds=[[1.5,1.8],[.9,1.2]],
        coverage=dict(scope='intrinsic_control_constraints',image_trials=0,full_evaluation=False,candidates=16,
            background_paths_per_candidate=20,rotating_control_paths_per_candidate=20,native_control_paths=640),
        native_random_policy='Seed1729 and the same20actual replica slots pair settings; rechecked old controls are fidelity checks, not extra independent observations.',
        selection_scope='Technical constraints only. No human/TEST outcome selects a point; image evaluation and nested human validation remain required.',
        human_fitting_allowed=False,full_human_fit_acceptance_met=False,point_accounting=point_accounting())
    result['plan_sha256']=fingerprint(result)
    return result
