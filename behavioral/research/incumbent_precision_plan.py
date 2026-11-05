"""One registered sensory-variance intervention on a frozen best connection.

Reconstruct/validate the entire old plan before explicitly extending it. Never
relax the old fixed-intrinsic contract or import its scores as this model's data.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.research import class_shared_coupling_plan as parent
from behavioral.research.class_shared_coupling_plan import load_capsule,NATIVE_SEED,PARENT_PHASE
from decision.synaptic_precision import SynapticCircuit

STAGE='goal34_fixed_incumbent_mean_matched_sensory_variance_R1'
DATA_PHASE='goal34_fixed_incumbent_precision_actual_R1'
BACKEND='two_gpu_incumbent_sensory_variance_v34'
CURRENT_PHASE='current_connection_a1_native_anchor'
AMPLITUDES=(1.5,2.5)


def extend(base,amplitude,anchor):
    parent.dispatch(base)
    if amplitude not in AMPLITUDES:raise ValueError('Only prospectively registered precision amplitudes')
    p=deepcopy(base);old=deepcopy(base['candidates'][0]);point=deepcopy(old)
    if old['circuit']['sensory_event_scale']!=1. or old['circuit']['ampa_decay_ms']!=2.:
        raise ValueError('Mean-matching starts from the exact a1/2ms parent')
    point['circuit']['sensory_event_scale']=float(amplitude)
    SynapticCircuit.from_dict(point['circuit'])
    key=fingerprint(dict(mapping=old['mapping_sha256'],physical=point['circuit'],scope=STAGE))
    point['id']='precision-'+key[:12]
    batches=deepcopy(base['batches'][:4])
    for b in base['batches'][4:6]:
        row=deepcopy(b);row['setting']=deepcopy(point);batches.append(row)
    current=deepcopy(anchor['batch']);current.update(index=6,phase=CURRENT_PHASE,setting=old)
    if current['setting']['mapping_sha256']!=anchor['mapping_sha256']:
        raise ValueError('Current connection anchor has a different effective mapping')
    batches.append(current)
    for b in base['batches'][6:]:
        row=deepcopy(b);row.update(index=len(batches),phase=DATA_PHASE,setting=deepcopy(point));batches.append(row)
    p.update(stage=STAGE,native_execution=BACKEND,batches=batches,candidates=[point],
        base_plan=base,amplitude=float(amplitude),current_input_anchor=anchor,
        parameter_order=['sensory_event_scale'],
        point=dict(parameter_key=key,parameters=dict(sensory_event_scale=float(amplitude)),
                   method='registered_incumbent_interaction_native_measurement'),
        variance_intervention=True,connector_weights_changed=False,
        connection_scope='Frozen selected current input; its historical human supervision remains declared.',
        limitation='R1 source0 ownTRAIN comparison, not final identity/R10 or human-fit acceptance.')
    p['coverage'].update(candidate_ids=[point['id']],scope=STAGE)
    p['plan_sha256']=fingerprint({n:v for n,v in p.items() if n!='plan_sha256'})
    return p


def make_plan(capsule,task,spec):
    if set(spec)!={'base_design','amplitude','current_anchor'}:raise ValueError('Explicit separate precision design')
    return extend(parent.make_plan(capsule,task,spec['base_design']),spec['amplitude'],spec['current_anchor'])


def dispatch(plan):
    expected=extend(plan['base_plan'],plan['amplitude'],plan['current_input_anchor'])
    if plan!=expected:raise ValueError('Native variance, clock, mapping, seed or canonical slot plan changed')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,parent_anchor_batch_index=3,current_anchor_batch_index=6,
        native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Unchanged paired physical streams required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('incumbent_precision_v34') is not True or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('required_GPU_workers')!=2
            or job.get('native_execution')!=BACKEND or job.get('connector_weights_changed') is not False):
        raise ValueError('Separate frozen-connection native precision intervention required')
    p=make_plan(capsule,job['tasks'][0],job['incumbent_precision_design'])
    if p!=job['native_plan']:raise ValueError('Immutable native precision plan differs')
    return p
