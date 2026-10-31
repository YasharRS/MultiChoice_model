"""Real full-circuit constraints before costly human-stimulus evaluation.

Directed one-coordinate compensations and a fixed Latin hypercube explore the
other five intrinsic dimensions at the NMDA extreme just measured. Controls
cannot supply a human fit score or count as noisy-image repetitions.
"""
from copy import deepcopy
import numpy as np
from scipy.stats import qmc
from behavioral.pilot.common import fingerprint
from behavioral.research.extended_plan import PARAMETER_ORDER,BOUNDS
from decision.extended import ExtendedCircuit

STAGE='intrinsic_balance_controls'


def candidates(task,case):
    if task not in ('3class','4class'):raise ValueError('Explicit task required')
    fast=task=='3class';tau=75. if fast else 150.
    manual=([dict(selective_recurrence_scale=1.15),dict(background_scale=1.05),dict(inhibition_scale=.9),
             dict(w_plus=1.7),dict(excitatory_tau_ms=15.),dict(w_plus=1.65,inhibition_scale=.95,background_scale=1.025,selective_recurrence_scale=1.075)]
            if fast else
            [dict(selective_recurrence_scale=2/3),dict(background_scale=.95),dict(inhibition_scale=1.1),
             dict(w_plus=1.5),dict(excitatory_tau_ms=25.),dict(w_plus=1.55,inhibition_scale=1.05,background_scale=.975,selective_recurrence_scale=.83)])
    order=('w_plus','inhibition_scale','background_scale','selective_recurrence_scale','excitatory_tau_ms')
    box=np.array([[1.6,1.9],[.75,1.],[1.,1.15],[1.,1.15],[10.,20.]] if fast else
                 [[1.4,1.6],[1.,1.25],[.85,1.],[.35,1.],[20.,40.]])
    points=qmc.LatinHypercube(5,seed=0).random(6);values=box[:,0]+points*(box[:,1]-box[:,0])
    parameters=[ExtendedCircuit(tau_nmda_ms=tau,**v) for v in manual]
    parameters += [ExtendedCircuit(tau_nmda_ms=tau,**dict(zip(order,row))) for row in values]
    return [dict(id=f'balance-{i:02d}',circuit=p.to_dict(),gain=8.,contrast=1.,window_ms=1000.,evidence_case=case,
                 proposal='directed_single_compensation' if i<6 else 'fixed_seed0_conditional_Latin_hypercube') for i,p in enumerate(parameters)]


def make_plan(capsule,task,settings):
    if len(settings)!=12 or len({c['id'] for c in settings})!=12:raise ValueError('Exactly twelve predeclared distinct constraint points required')
    k=int(task[0]);batches=[];seen=set()
    for c in settings:
        p=ExtendedCircuit.from_dict(c['circuit']);point=np.array([getattr(p,key) for key in PARAMETER_ORDER])
        if np.any(point<BOUNDS[:,0]) or np.any(point>BOUNDS[:,1]):raise ValueError('Control point outside the existing extended intrinsic domain')
        if c['evidence_case'] not in capsule.cases or any(c[key]!=v for key,v in [('gain',8.),('contrast',1.),('window_ms',1000.)]):raise ValueError('Do not alter the fixed sensory scale/envelope')
        digest=fingerprint(p.to_dict())
        if digest in seen:raise ValueError('A control point was duplicated')
        seen.add(digest);setting=dict(c,mapping_sha256=capsule.cases[c['evidence_case']]['mapping_sha256'])
        blank=[dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)]
        rotating=[dict(control='equal' if s%(k+1)==0 else 'preferred',preferred=s%(k+1)-1,
                       source_id=f'control/{s%(k+1)-1}',label=-1,noise_level=0.,repeat=s//(k+1)) for s in range(20)]
        for phase,items in [('background_control',blank),('rotating_control',rotating)]:
            batches.append(dict(index=len(batches),phase=phase,items=items,setting=deepcopy(setting)))
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage=STAGE,seed=1729,batch_size=20,batches=batches,
        candidates=settings,human_outcomes_included=False,independent_final_test=False,sensory_kind='prepared_evidence_capsule',
        sources=[],sources_per_class=0,parameter_order=list(PARAMETER_ORDER),search_bounds=BOUNDS.tolist(),
        coverage=dict(scope='intrinsic_control_constraints',image_trials=0,full_evaluation=False,candidates=12,
                      background_paths_per_candidate=20,rotating_control_paths_per_candidate=20,native_control_paths=480),
        native_random_policy='Native seed1729 and the same twenty actual replica slots pair candidate controls. Repeated controls from older jobs are not new independent observations.',
        selection_scope='Technical constraints only. Control qualification is not human fit quality; later actual noisy-stimulus evaluation and internal human CV remain required.',
        full_human_fit_acceptance_met=False)
    result['plan_sha256']=fingerprint(result);return result
