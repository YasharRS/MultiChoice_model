"""A bounded native-optimization step along an independently learned bridge.

M_eta = I + eta*(M-I) is one GLOBAL matrix, constrained nonnegative and row-
stochastic. Contrast acts per bin with a class-symmetric convex combination.
No probabilities, image normalization, targets or extra spikes enter Wang.
"""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np

from bridge.data import sha256
from bridge.class_mix_capsule import EvidenceCapsule as OriginalCapsule, apply_matrix
from decision.nmda_charge import ExtendedCircuit

NAME='class-mix-native-step-source0'


def step_matrix(original, strength):
    m=np.asarray(original,dtype=np.float64)
    if (m.shape!=(4,4) or not np.isfinite(m).all() or not 1.<=strength<=3.5
            or np.any(m<0) or not np.allclose(m.sum(1),1.,rtol=0,atol=1e-9)):
        raise ValueError('Registered global mixing direction/strength required')
    result=np.eye(4)+float(strength)*(m-np.eye(4))
    apply_matrix(np.zeros((1,30,4)),result)
    return result


def compress(evidence, contrast):
    e=np.asarray(evidence,dtype=np.float64)
    if (e.shape[-2:]!=(30,4) or not np.isfinite(e).all() or np.any(e<0)
            or not .0625<=contrast<=.5):
        raise ValueError('Registered nonnegative evidence/contrast required')
    result=contrast*e+(1.-contrast)*e.mean(axis=-1,keepdims=True)
    if not np.allclose(result.sum(-1),e.sum(-1),rtol=1e-12,atol=1e-8):
        raise ValueError('Contrast changed per-bin total input')
    return result


class EvidenceCapsule:
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if (not self.root.name.startswith('class_mix_step_evidence_p')
                or sha256(path)!=manifest_sha256):
            raise ValueError('Separate immutable native-step capsule required')
        m=json.loads(path.read_text())
        if (m['schema']!='human_ownTRAIN_post_ReLU_native_step_v29' or task!='4class'
                or m['task']!=task or m['context']!='source_0' or not m['human_supervision_used']
                or any(m[k] for k in ('raw_human_records_included','human_response_targets_included',
                                     'held_human_outcomes_used','SNN_training','native_effect_verified'))):
            raise ValueError('Truthful ownTRAIN native-proposal scope required')
        self.original=OriginalCapsule(self.root.parent/'class_mix_evidence',
            m['learned_matrix_capsule_sha256'],task,checkpoint_sha256)
        self.base=self.original.base
        if (m['original_ownTRAIN_signature']!=self.original.manifest['original_ownTRAIN_signature']
                or m['fixed_scale95']!=self.original.manifest['fixed_scale95']
                or m['upstream_visual_mapping_sha256']!=self.original.manifest['upstream_visual_mapping_sha256']):
            raise ValueError('Frozen owner/SNN/visual head/q95 changed')
        self.matrix=step_matrix(self.original.matrix,m['strength'])
        matrix_path=(self.root/'matrix.npy')
        if sha256(matrix_path)!=m['matrix_sha256']:
            raise ValueError('Derived global matrix changed')
        if not np.array_equal(self.matrix,np.load(matrix_path,allow_pickle=False)):
            raise ValueError('Stored matrix differs from registered direction/step')
        self.task=task;self.manifest=m;self.classes=self.base.classes;self.samples=self.base.samples
        self.cases=dict(self.base.cases)
        self.cases[NAME]=dict(family='human_ownTRAIN_global_class_mix_native_step',
            representation='regional_sum',temporal=True,mapping_sha256=m['matrix_sha256'],
            upstream_visual_mapping_sha256=m['upstream_visual_mapping_sha256'],
            positive_scale95=m['fixed_scale95'],human_supervision_used=True,
            original_ownTRAIN_signature=m['original_ownTRAIN_signature'])

    def evidence(self,name,item):
        original=self.base.evidence('causal-kernel',item)
        if name=='causal-kernel':return original
        if name!=NAME or item['split']!='test_noisy':raise ValueError('Only declared noisy TRAIN native proposal')
        return apply_matrix(original,self.matrix)

    def gain_hz(self,name,multiplier):
        if name not in self.cases or multiplier!=8.:
            raise ValueError('Frozen task-wide gain8 required')
        return 320./self.manifest['fixed_scale95']


def batch_input(capsule,batch,cfg):
    from behavioral.research.connector_gpu import batch_input as retained
    from decision.extended import ExtendedCircuit as OriginalCircuit
    from bridge.schedule import construct_schedule
    setting=batch['setting'];human=setting['evidence_case']==NAME
    if (type(capsule) is not EvidenceCapsule or cfg.n_choices!=4 or cfg.batch_size!=20
            or cfg.dt_ms!=.1 or cfg.duration_ms!=3000. or cfg.stim_off_ms!=1050.
            or setting['circuit']!=ExtendedCircuit().to_dict() or setting['gain']!=8.
            or setting['window_ms']!=1000.):raise ValueError('Frozen full physical Wang contract required')
    if human and (setting['class_mix_strength']!=capsule.manifest['strength']
            or setting['contrast']!=capsule.manifest['contrast']):
        raise ValueError('Different native proposal in same capsule')
    neutral=deepcopy(batch);neutral['setting']['contrast']=1.
    neutral['setting']['circuit']=OriginalCircuit().to_dict()
    e,gain,slots,physical,schedule=retained(capsule,neutral,cfg)
    nominal=all('control' in batch['items'][s] for s in slots)
    if human and not nominal:
        e=compress(e,setting['contrast'])
        schedule=construct_schedule(e,gain,offset_ms=1050.)
    if np.any(schedule<0) or schedule.max()*.0001>1:
        raise ValueError('Nonnegative Poisson Hz domain exceeded; no clipping')
    audit=dict(spec=dict(evidence_case=setting['evidence_case'],mapping_sha256=capsule.cases[setting['evidence_case']]['mapping_sha256']),
        human_supervision_used=human,visual_TRAIN_only=not human,raw_human_records_included=False,
        human_response_targets_included=False,human_probabilities_used_as_rates=False,
        per_image_normalization=False,static_visual_TRAIN_q95=capsule.manifest['fixed_scale95'],
        upstream_visual_mapping_sha256=capsule.manifest['upstream_visual_mapping_sha256'],
        global_strength=setting.get('class_mix_strength',0.),global_contrast=setting['contrast'],
        input_program='e=ReLU(phiW);M_eta=I+eta(M-I);v=e@M_eta;c*v+(1-c)*mean_classes(v);rawPoissonHz',
        trials=[dict(slot=s,matrix_applied=human and not nominal,contrast_applied=human and not nominal,
                     **batch['items'][s]) for s in slots])
    return e,gain,slots,ExtendedCircuit(),schedule,audit
