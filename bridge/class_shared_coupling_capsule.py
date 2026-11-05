"""Explicit human-TRAIN class-shared transfer on an intact frozen parent.

The original visual-only/human-head capsule guards are delegated to, never
relaxed. Only learned transfer weights and model/stimulus metadata belong in
this capsule. Human response matrices and participant records stay local.
"""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.research.goal33_shared_coupling import operator, transform
from .data import sha256

CASE = 'class-shared-transfer'
SCHEMA = 'human_TRAIN_class_shared_transfer_v33'
ORDER = ('mix', 'gain', 'temporal_tilt')
FIELDS = {'schema', 'task', 'classes', 'identity', 'parent', 'weights', 'parameters',
          'context', 'TRAIN_signature', 'training_scope', 'human_supervision_used',
          'raw_human_records_included', 'human_response_targets_included',
          'SNN_training', 'per_image_normalization', 'probabilities_are_sensory_input',
          'mapping_sha256'}
PARENT_FIELDS = {'directory', 'manifest_sha256', 'case', 'mapping_sha256',
                 'contrast', 'positive_scale95', 'circuit'}
HEADS = {
    '3class': '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591',
    '4class': '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'}


def mapping_identity(manifest):
    """Hash the effective connection, including its fixed supervised direction."""
    return fingerprint({n: manifest[n] for n in sorted(FIELDS - {'mapping_sha256'})})


def parameters(value):
    if (set(value) != set(ORDER) or any(type(value[n]) not in (int, float) for n in ORDER)
            or not np.isfinite([value[n] for n in ORDER]).all()
            or not 0 <= value['mix'] <= 1 or not .5 <= value['gain'] <= 1.25
            or not -.5 <= value['temporal_tilt'] <= .5):
        raise ValueError('Exactly three bounded common transfer settings required')
    return {n: float(value[n]) for n in ORDER}


def load_parent(root, digest, task, checkpoint):
    if task == '3class':
        from .incumbent_wang_capsule import EvidenceCapsule
    elif task == '4class':
        from .frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
    else:
        raise ValueError('Original independent three/four-choice tasks only')
    return EvidenceCapsule(root, digest, task, checkpoint)


class ClassSharedEvidenceCapsule:
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        self.root = Path(root).resolve()
        if (self.root.name != 'class_shared_evidence'
                or sha256(self.root/'manifest.json') != manifest_sha256):
            raise ValueError('Exact separate supervised transfer manifest required')
        m = json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        if (set(m) != FIELDS or m['schema'] != SCHEMA or m['task'] != task
                or task not in HEADS or m['context'] != 'source_0'
                or m['training_scope'] != 'human_ownTRAIN_native_response_proposal_direction'
                or m['human_supervision_used'] is not True
                or any(m[n] is not False for n in ('raw_human_records_included',
                    'human_response_targets_included', 'SNN_training',
                    'per_image_normalization', 'probabilities_are_sensory_input'))
                or len(m['TRAIN_signature']) != 64 or m['mapping_sha256'] != mapping_identity(m)):
            raise ValueError('Wrong, contaminated or misleading supervised transfer identity')
        p = m['parent']; directory = 'human_evidence' if task == '3class' else 'evidence_inputs'
        if (set(p) != PARENT_FIELDS or p['directory'] != directory
                or p['case'] != ('source_0' if task == '3class' else 'causal-kernel')
                or p['mapping_sha256'] != HEADS[task]
                or p['contrast'] != (.25 if task == '3class' else 1.)):
            raise ValueError('Exact separately guarded parent required')
        self.base = load_parent(self.root.parent/directory, p['manifest_sha256'], task, checkpoint_sha256)
        parent_case = self.base.cases[p['case']]
        if (m['identity'] != self.base.manifest['identity']
                or m['classes'] != list(self.base.classes)
                or parent_case['mapping_sha256'] != p['mapping_sha256']
                or parent_case['positive_scale95'] != p['positive_scale95']):
            raise ValueError('Frozen parent SNN/head/class order/TRAIN scale changed')
        from decision.synaptic_precision import SynapticCircuit
        if SynapticCircuit.from_dict(p['circuit']).to_dict() != p['circuit']:
            raise ValueError('Complete immutable parent circuit required')
        self.settings = parameters(m['parameters'])
        w = m['weights']
        if set(w) != {'relative_path', 'sha256'} or w['relative_path'] != 'operator_weights.npz':
            raise ValueError('Only the bound learned transfer weights may be loaded')
        path = self.root/w['relative_path']
        if sha256(path) != w['sha256']:
            raise ValueError('Transfer weights changed')
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {'C_direction', 'maximum_direction_strength'}:
                raise ValueError('Response targets or undeclared payload in transfer file')
            self.direction = z['C_direction'].copy()
            strength = z['maximum_direction_strength']
            if self.direction.dtype != np.float64 or strength.dtype != np.float64 or strength.shape != ():
                raise ValueError('Exact float64 learned direction required')
            self.maximum_strength = float(strength)
        self.B = operator(self.direction, self.maximum_strength, self.settings['mix'])
        self.classes, self.samples, self.task, self.manifest = self.base.classes, self.base.samples, task, m
        raw = self.base.arrays[p['case']]['test_noisy']
        # Same operation/order as the unchanged parent's MeanPreservingEvidence.
        parent = raw.copy() if p['contrast'] == 1 else p['contrast']*raw+(1-p['contrast'])*raw.mean(axis=2, keepdims=True)
        self.parent_evidence = parent
        e = transform(parent, self.direction, self.maximum_strength, **self.settings)
        if len(e) != 180*len(self.classes):
            raise ValueError('All original presented noisy images are required')
        e.setflags(write=False); parent.setflags(write=False)
        self.arrays = {'causal-kernel': self.base.arrays['causal-kernel'], CASE: {'test_noisy': e}}
        self.cases = {'causal-kernel': self.base.cases['causal-kernel'], CASE: dict(
            mapping_sha256=m['mapping_sha256'], parent_mapping_sha256=p['mapping_sha256'],
            positive_scale95=p['positive_scale95'], family=SCHEMA,
            representation='regional_sum', temporal=True, human_supervision_used=True)}

    def gain_hz(self, name, multiplier):
        if name not in self.cases or not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('Finite positive common physical gain required')
        return 40.*float(multiplier)/self.cases[name]['positive_scale95']

    def evidence(self, name, item):
        if name == 'causal-kernel':
            return self.base.evidence(name, item)
        if name != CASE or item['split'] != 'test_noisy' or type(item['index']) is not int:
            raise ValueError('Original aligned noisy image input required')
        i = item['index']
        if not 0 <= i < len(self.samples['test_noisy']):
            raise ValueError('Image index outside the bound capsule')
        row = self.samples['test_noisy'][i]
        if any(item[n] != row[n] for n in ('source_id', 'label', 'noise_level')):
            raise ValueError('Image/source/class/noise alignment changed')
        return self.arrays[CASE]['test_noisy'][i].copy()


def batch_input(capsule, batch, cfg):
    """New explicit sensory scope; original full physical runtime parameters."""
    from behavioral.research.connector_gpu import batch_input as original
    from .synaptic_image_capsule import split_circuit
    from decision.synaptic_precision import mean_matched_schedule
    from decision.inputs import RateSchedule
    if (not isinstance(capsule, ClassSharedEvidenceCapsule) or cfg.n_choices != len(capsule.classes)
            or cfg.batch_size != 20 or cfg.dt_ms != .1 or cfg.duration_ms != 3000.
            or cfg.stim_on_ms != 50. or cfg.stim_off_ms != 1050.
            or batch['setting']['window_ms'] != 1000. or batch['setting']['contrast'] != 1.
            or batch['setting']['gain'] != (16. if cfg.n_choices == 3 else 8.)):
        raise ValueError('Fixed parent clock, neutral contrast and original Hz scale required')
    name = batch['setting']['evidence_case']
    if name not in capsule.cases or batch['setting']['mapping_sha256'] != capsule.cases[name]['mapping_sha256']:
        raise ValueError('Undeclared effective connection')
    physical, retained = split_circuit(batch['setting']['circuit'])
    if name == CASE and physical.to_dict() != capsule.manifest['parent']['circuit']:
        raise ValueError('This block holds the qualified parent intrinsic point fixed')
    neutral = deepcopy(batch); neutral['setting']['circuit'] = retained.to_dict()
    e, reference_gain, valid, returned, schedule = original(capsule, neutral, cfg)
    if returned.to_dict() != retained.to_dict():
        raise ValueError('Sensory transfer changed the physical circuit')
    divisor = physical.sensory_event_scale*physical.ampa_decay_ms/2.
    gain = reference_gain/divisor
    schedule = mean_matched_schedule(RateSchedule(schedule), cfg, physical).rates_hz
    if not np.isfinite(schedule).all() or np.any(schedule < 0) or float(schedule.max())*cfg.dt_ms/1000 > 1:
        raise ValueError('Invalid native Hz/Bernoulli domain; never clip')
    controls = all('control' in batch['items'][s] for s in valid)
    applied = name == CASE and not controls
    audit = dict(spec=dict(evidence_case=name, mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=name == CASE, visual_TRAIN_only=name == 'causal-kernel',
        training_scope=SCHEMA if name == CASE else 'unchanged_visual_TRAIN_replay_anchor',
        class_shared_transfer_applied=applied,
        nominal_controls_are_direct_class_rates_bypassing_transfer=controls,
        controls_test_circuit_not_end_to_end_image_quality=controls,
        raw_human_records_included=False, human_response_targets_included=False,
        probabilities_used_as_sensory_input=False, per_image_normalization=False,
        static_clean_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        parameters=capsule.settings if applied else None,
        parent_mapping_sha256=capsule.manifest['parent']['mapping_sha256'] if name == CASE else None,
        maximum_rate_hz=float(schedule.max()),
        trials=[dict(slot=s, **batch['items'][s]) for s in valid])
    return e, gain, valid, physical, schedule, audit
