"""Explicit pre-contrast class-column/gain/contrast native experiment.

This new operator is distinct from Goal35's post-contrast column pilot. Only
an independently replayed neutral setting may be shared between the families.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import math
import numpy as np
from behavioral.pilot.common import fingerprint,read,sha
from behavioral.research.current_noisy_r10 import NATIVE_SEED
from behavioral.pilot.gpu import validate_plan
from decision.synaptic_precision import SynapticCircuit
from decision.config import WangConfig

SCHEMA='precontrast_column_gain_contrast_capsule_v1'
STAGE='precontrast_column_gain_contrast_ownTRAIN_pilot_R1'
DATA_PHASE='column_joint_actual_image_R1'
PARENT_PHASE='fixed_parent_native_anchor'
BACKEND='two_gpu_precontrast_column_joint_v1'
LOG_BOUND=float.fromhex('0x1.8663f793c46ccp-4')  # log(1.10), frozen below by explicit bounds


def order(k):return [f'u{i}' for i in range(k-1)]+['log2_gain','contrast']


def parameters(value,k):
    if set(value)!=set(order(k)) or k not in (3,4):raise ValueError('Declared 4D/5D point required')
    p={n:float(value[n]) for n in order(k)}
    if not all(math.isfinite(v) for v in p.values()):raise ValueError('Finite parameters required')
    logs=[p[f'u{i}'] for i in range(k-1)];logs.append(-sum(logs))
    if max(map(abs,logs))>.09531017980432493+1e-15 or abs(p['log2_gain'])>1:
        raise ValueError('Bounded class columns and gain ratio required')
    lo,hi=(.125,.5) if k==3 else (.5,1.25)
    if not lo<=p['contrast']<=hi:raise ValueError('Contrast outside registered task trust region')
    return p,np.array(logs,dtype=np.float64)


def transform(raw,value):
    raw=np.asarray(raw)
    k=raw.shape[-1];p,logs=parameters(value,k)
    if raw.dtype!=np.float64 or raw.ndim not in (2,3) or not np.isfinite(raw).all() or np.any(raw<0):
        raise ValueError('Raw ordered nonnegative float64 spike-derived evidence required')
    scaled=raw.copy() if not np.any(logs) else raw*np.exp(logs)
    c=p['contrast']
    if c==1:return scaled
    # Same arithmetic as protected parent at u=0; no per-image normalization.
    return np.maximum(c*scaled+(1-c)*scaled.mean(axis=-1,keepdims=True),0.)


def mapping_key(parent_mapping,value,k):
    _,logs=parameters(value,k)
    if not np.any(logs):
        return parent_mapping
    return fingerprint(dict(operator='W0_diag_positive_before_contrast',parent_mapping=parent_mapping,
                            log_class_columns=logs.tolist()))


class EvidenceCapsule:
    def __init__(self,root,manifest_sha256,task,checkpoint):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if sha(path)!=manifest_sha256:raise ValueError('New capsule manifest hash differs')
        m=read(path);k=int(task[0])
        if (m['schema']!=SCHEMA or m['task']!=task or m['identity']['checkpoint_sha256']!=checkpoint
            or m['raw_human_records_included'] or m['human_response_targets_included']
            or m['SNN_training'] or m['per_image_normalization'] or m['probabilities_are_sensory_input']):
            raise ValueError('Scientific identity/privacy contract differs')
        parent=(self.root.parent/m['parent']['directory']).resolve()
        if not parent.is_relative_to(self.root.parent):raise ValueError('Parent escaped source')
        if k==3:
            from bridge.incumbent_wang_capsule import EvidenceCapsule as Base
        else:
            from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as Base
        self.base=Base(parent,m['parent']['manifest_sha256'],task,checkpoint)
        self.manifest=deepcopy(m);self.task=task;self.classes=self.base.classes;self.samples=self.base.samples
        case=self.base.cases[m['parent']['case']]
        if case['mapping_sha256']!=m['parent']['mapping_sha256'] or case['positive_scale95']!=m['parent']['positive_scale95']:
            raise ValueError('Parent head or fixed TRAIN scale changed')
        self.cases=deepcopy(self.base.cases);self.settings={};self._sig=fingerprint(m)
        for name,point in m['points'].items():
            p,logs=parameters(point['parameters'],k)
            if point['mapping_sha256']!=mapping_key(case['mapping_sha256'],p,k):raise ValueError('Column mapping identity differs')
            self.settings[name]=p
            self.cases[name]=deepcopy(case)
            if np.any(logs):
                self.cases[name].update(mapping_sha256=point['mapping_sha256'],
                    human_supervision_used=True,training_scope='native_human_ownTRAIN_column_gain_contrast',bias=False)

    def gain_hz(self,name,multiplier):
        if fingerprint(self.manifest)!=self._sig or name not in self.cases or not np.isfinite(multiplier) or multiplier<=0:
            raise ValueError('Runtime mutation or invalid gain')
        return 40.*float(multiplier)/self.cases[name]['positive_scale95']

    def evidence(self,name,item):
        if name not in self.settings:return self.base.evidence(name,item)
        if fingerprint(self.manifest)!=self._sig:raise ValueError('Runtime capsule mutation')
        raw=self.base.evidence(self.manifest['parent']['case'],item)
        return transform(raw,self.settings[name])


load_capsule=EvidenceCapsule


def metadata_capsule(capsule,batch):
    return capsule if batch['setting']['evidence_case'] in capsule.settings else capsule.base


def batch_input(capsule,batch,cfg):
    from bridge.synaptic_image_capsule import batch_input as retained
    from behavioral.research.connector_gpu import control_evidence
    from bridge.schedule import construct_schedule
    setting=batch['setting'];name=setting['evidence_case']
    if name not in capsule.settings:return retained(capsule.base,batch,cfg)
    k=cfg.n_choices;p,logs=parameters(capsule.settings[name],k)
    expected_gain=(16. if k==3 else 8.)*2**p['log2_gain']
    if (cfg.batch_size!=20 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000 or cfg.stim_on_ms!=50 or cfg.stim_off_ms!=1050
        or setting['gain']!=expected_gain or setting['contrast']!=1. or setting['window_ms']!=1000
        or setting['circuit']!=capsule.manifest['parent']['circuit']
        or setting['mapping_sha256']!=capsule.cases[name]['mapping_sha256']):
        raise ValueError('Frozen circuit/input timing or pending point changed')
    physical=SynapticCircuit.from_dict(setting['circuit'])
    if physical.sensory_event_scale!=1 or physical.ampa_decay_ms!=2:raise ValueError('Sensory event kinetics fixed in this block')
    gain=capsule.gain_hz(name,setting['gain']);e=np.zeros((20,30,k),dtype=np.float64);slots=[]
    for slot,item in enumerate(batch['items']):
        if item is None:continue
        e[slot]=control_evidence(item,k,gain) if 'control' in item else capsule.evidence(name,item)
        slots.append(slot)
    schedule=construct_schedule(e,gain,dt_ms=.1,duration_ms=3000,onset_ms=50,offset_ms=1050)
    columns_changed=bool(np.any(logs))
    human_connector=columns_changed or k==3
    audit=dict(spec=dict(evidence_case=name,mapping_sha256=setting['mapping_sha256'],parameters=p),
        human_supervision_used=human_connector,visual_TRAIN_only=not human_connector,raw_human_records_included=False,
        human_response_targets_included=False,probabilities_used_as_sensory_input=False,per_image_normalization=False,
        static_clean_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        input_program='W0_diag_positive_then_contrast_then_fixed_scale_Hz',
        trials=[dict(slot=s,**batch['items'][s]) for s in slots])
    if not columns_changed:
        audit.update(connector_weights_changed=False, input_parameters_scored_on_ownTRAIN=True)
    return e,gain,slots,physical,schedule,audit


def verify_fixed_parent(raw,evidence,gain,job):
    from behavioral.research.class_shared_coupling_input import compare_fixed_parent
    spec=job['parent_anchor'];root=Path(__file__).resolve().parents[2]
    path=(root/spec['relative_path']).resolve()
    if not path.is_relative_to(root) or sha(path)!=spec['sha256']:raise ValueError('Frozen native parent anchor changed')
    with np.load(path,allow_pickle=False) as a:old={n:a[n].copy() for n in a.files}
    checks=compare_fixed_parent(old,raw,evidence,gain)
    return dict(status='verified',checks=checks,anchor_sha256=spec['sha256'],technical_anchor_not_a_scored_new_trial=True)


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:
        raise ValueError('Registered dual-GPU plan identity differs')
    if fingerprint({k:v for k,v in plan.items() if k!='plan_sha256'})!=plan['plan_sha256']:
        raise ValueError('Native plan hash differs')
    expected=set(plan['coverage']['image_indices']);seen={c['id']:set() for c in plan['candidates']}
    points={c['id']:c for c in plan['candidates']}
    for b in plan['batches']:
        if b['phase']!=DATA_PHASE:continue
        if b['setting']!=points[b['setting']['id']]:raise ValueError('Foreign setting in data')
        for slot,item in enumerate(b['items']):
            if item is None:continue
            identity=(item['index'],item['repeat'])
            if identity in seen[b['setting']['id']] or item['expected_slot']!=slot or 'control' in item:
                raise ValueError('Duplicate or misaligned actual image path')
            seen[b['setting']['id']].add(identity)
    repeats=plan['coverage']['native_repeats_per_image']
    target={(i,r) for i in expected for r in range(repeats)}
    if any(v!=target for v in seen.values()):raise ValueError('Incomplete per-candidate coverage')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,parent_anchor_batch_index=3,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Paired physical seed differs')
    return NATIVE_SEED


def make_plan(capsule,task,spec):
    k=int(task[0]);reference=deepcopy(spec['reference_candidate'])
    # Rebuild the frozen full-reference image order and rotated slot assignment
    # directly. Calling the full-evaluation planner here would evaluate the
    # fitted parent capsule (which intentionally stores noisy stimuli only).
    samples=capsule.samples['test_noisy']
    if len(samples)!=180*k:raise ValueError('All original presented noisy inputs required for stream identity')
    ordered=sorted(range(len(samples)),key=lambda i:hashlib.sha256(
        ('0|full-repeated|test_noisy|'+samples[i]['source_id']+'|'+format(samples[i]['noise_level'],'.12g')).encode()).hexdigest())
    repeats=spec['repeats'];streams={}
    for repeat in range(repeats):
        current={}
        for position,index in enumerate(ordered):
            row=samples[index]
            current[index]=dict(split='test_noisy',index=index,source_id=row['source_id'],label=row['label'],
                noise_level=row['noise_level'],repeat=repeat,role='full_repeated_evaluation',
                expected_slot=(position%20+repeat)%20)
        streams[repeat]=current
    batches=deepcopy(spec['anchor_batches']);parent=deepcopy(spec['parent_anchor_batch'])
    parent.update(index=3,phase=PARENT_PHASE);batches.append(parent);candidates=[]
    for name,p in capsule.settings.items():
        candidate=dict(id=name,gain=(16. if k==3 else 8.)*2**p['log2_gain'],contrast=1.,window_ms=1000.,
            evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256'],circuit=deepcopy(capsule.manifest['parent']['circuit']))
        candidates.append(candidate)
        for phase in ('background_control','rotating_control'):
            b=deepcopy(next(b for b in batches[:2] if b['phase']==phase))
            b.update(index=len(batches),setting=deepcopy(candidate));batches.append(b)
        for repeat in range(repeats):
            buckets={s:[] for s in range(20)}
            for index in spec['pilot_selection']['image_indices']:
                item=deepcopy(streams[repeat][index]);item['role']='actual_joint_column_gain_contrast_pilot'
                buckets[item['expected_slot']].append(item)
            for pos in range(max(map(len,buckets.values()))):
                items=[buckets[s][pos] if pos<len(buckets[s]) else None for s in range(20)]
                batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(candidate),items=items))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,
        batch_size=20,batches=batches,candidates=candidates,reference_candidate=reference,native_execution=BACKEND,
        human_outcomes_included=False,raw_human_records_included=False,new_SNN_training=False,
        intrinsic_parameters_fitted_in_this_block=False,owner=dict(task=task,context='source_0'),
        coverage=dict(scope='balanced_ownTRAIN_pilot',image_indices=spec['pilot_selection']['image_indices'],
            noisy_images=len(spec['pilot_selection']['image_indices']),native_repeats_per_image=repeats,
            native_data_paths=len(spec['pilot_selection']['image_indices'])*repeats*len(candidates),
            full_presented_stimulus_coverage=False,full_presented_noisy_coverage=False,clean_images_simulated=0,final_R10_confirmation=False),
        goal_complete=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan
