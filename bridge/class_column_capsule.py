"""Immutable class-shared column cases on the exact human-TRAIN K3 parent.

The aggregate table permits compile sharing between declared point identities.
It does not permit image-specific weights, mutable runtime parameters, or human
observations in a GPU capsule. Original human/visual parent guards are delegated
to without changing their sources or training-scope claims.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.class_column_transfer import (
    CLASSES, parameters, transform, multipliers, regularization)
from .data import sha256

SCHEMA = 'human_TRAIN_class_column_native_v35'
CASE = 'class-column-native'
TRAINING_SCOPE = 'human_ownTRAIN_native_class_column_credit'
HEAD_SHA256 = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
CHECKPOINT_SHA256 = '616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'
PARENT_MANIFEST_SHA256 = '6dea6d71660810c74a6aa2839c2b4a597fbdbc56f9766e0f5c130f551f351bb4'
TRAIN_SIGNATURE = 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d'
POSITIVE_SCALE95 = 1.0730018794008156
PARENT_CONTRAST = .25
FIELDS = {'schema', 'task', 'classes', 'identity', 'parent', 'points', 'context',
          'TRAIN_signature', 'training_scope', 'human_supervision_used',
          'raw_human_records_included', 'human_response_targets_included',
          'SNN_training', 'per_image_normalization',
          'probabilities_are_sensory_input', 'mapping_sha256'}
PARENT_FIELDS = {'directory', 'manifest_sha256', 'case', 'mapping_sha256',
                 'contrast', 'positive_scale95', 'circuit'}
POINT_FIELDS = {'parameters', 'mapping_sha256'}


def parent_circuit():
    """A fresh canonical dictionary for the measured t11 intrinsic point."""
    from decision.synaptic_precision import SynapticCircuit
    return SynapticCircuit(
        w_plus=1.6, inhibition_scale=1., tau_nmda_ms=100.64713821411132,
        background_scale=.9996754301786422, selective_recurrence_scale=1.,
        excitatory_tau_ms=19.486701097488403,
        nmda_conductance_scale=.9953058230876922,
        inhibitory_tau_ms=10.026269855499267, ampa_decay_ms=2.,
        gaba_decay_ms=4.886333732604981, sensory_event_scale=1.).to_dict()


def case_id(name):
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', name):
        raise ValueError('A safe immutable point name is required')
    return 'class-column-' + name


def mapping_identity(manifest):
    """Bind the full aggregate point table and shared scientific identity."""
    return fingerprint({n: manifest[n] for n in sorted(FIELDS - {'mapping_sha256'})})


def point_mapping_identity(manifest, name):
    """Bind one fixed connection without a circular dependency on other cases."""
    case_id(name)
    shared = {n: manifest[n] for n in sorted(FIELDS - {'mapping_sha256', 'points'})}
    return fingerprint(dict(shared, point_name=name,
                            parameters=parameters(manifest['points'][name]['parameters'])))


def load_parent(root, digest, task, checkpoint):
    from .incumbent_wang_capsule import EvidenceCapsule
    return EvidenceCapsule(root, digest, task, checkpoint)


class ClassColumnEvidenceCapsule:
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        self.root = Path(root).resolve()
        path = self.root / 'manifest.json'
        if (self.root.name != 'class_column_evidence'
                or sha256(path) != manifest_sha256
                or {p.name for p in self.root.iterdir()} != {'manifest.json'}):
            raise ValueError('Exact manifest-only class-column capsule required')
        m = json.loads(path.read_text(encoding='utf-8'))
        if (set(m) != FIELDS or m['schema'] != SCHEMA or task != '3class'
                or m['task'] != task or checkpoint_sha256 != CHECKPOINT_SHA256
                or m['classes'] != list(CLASSES) or m['context'] != 'source_0'
                or m['TRAIN_signature'] != TRAIN_SIGNATURE
                or m['training_scope'] != TRAINING_SCOPE
                or m['human_supervision_used'] is not True
                or any(m[n] is not False for n in ('raw_human_records_included',
                    'human_response_targets_included', 'SNN_training',
                    'per_image_normalization', 'probabilities_are_sensory_input'))
                or m['mapping_sha256'] != mapping_identity(m)):
            raise ValueError('Wrong class-column supervision, task, or aggregate identity')
        parent = m['parent']
        if (set(parent) != PARENT_FIELDS or parent['directory'] != 'human_evidence'
                or parent['manifest_sha256'] != PARENT_MANIFEST_SHA256
                or parent['case'] != 'source_0' or parent['mapping_sha256'] != HEAD_SHA256
                or parent['contrast'] != PARENT_CONTRAST
                or parent['positive_scale95'] != POSITIVE_SCALE95
                or parent['circuit'] != parent_circuit()):
            raise ValueError('Only the exact measured frozen9506/t11 parent is supported')
        points = m['points']
        if not isinstance(points, dict) or not 1 <= len(points) <= 9:
            raise ValueError('One to nine prospectively declared fixed points required')
        seen = set()
        for name, point in points.items():
            case_id(name)
            if not isinstance(point, dict) or set(point) != POINT_FIELDS:
                raise ValueError('Only explicit point parameters and identity may be transported')
            value = parameters(point['parameters'])
            if point['mapping_sha256'] != point_mapping_identity(m, name):
                raise ValueError('Class-column point parameters or scientific identity changed')
            key = tuple(value[n] for n in ('u_cow', 'u_dog'))
            if key in seen:
                raise ValueError('Duplicate parameter points must not create extra observations')
            seen.add(key)
        self.base = load_parent(self.root.parent / parent['directory'],
                                parent['manifest_sha256'], task, checkpoint_sha256)
        self.manifest = deepcopy(m)
        self.task, self.classes, self.samples = task, self.base.classes, self.base.samples
        self.point_cases = {name: case_id(name) for name in points}
        self.case_points = {case: name for name, case in self.point_cases.items()}
        self.point_parameters = {name: parameters(point['parameters'])
                                 for name, point in points.items()}
        self.settings = deepcopy(self.point_parameters)
        self._aggregate_identity = m['mapping_sha256']
        self._bound_parameters = deepcopy(self.point_parameters)
        self._parent = deepcopy(parent)
        self._check_parent()
        raw = self.base.arrays['source_0']['test_noisy']
        if (raw.dtype != np.float64 or raw.shape != (540, 30, 3)
                or len(self.samples['test_noisy']) != 540 or raw.flags.writeable):
            raise ValueError('Exact immutable full presented parent evidence is required')
        self._raw = raw
        # Same arithmetic and reduction axis as the incumbent's per-image view.
        self.parent_evidence = PARENT_CONTRAST * raw + (1-PARENT_CONTRAST) * raw.mean(axis=2, keepdims=True)
        self.parent_evidence.setflags(write=False)
        self.arrays = {'causal-kernel': self.base.arrays['causal-kernel']}
        self.cases = {'causal-kernel': deepcopy(self.base.cases['causal-kernel'])}
        self._point_arrays = {}
        for name, case in self.point_cases.items():
            evidence = transform(self.parent_evidence, self.point_parameters[name])
            evidence.setflags(write=False)
            self.arrays[case] = {'test_noisy': evidence}
            self._point_arrays[case] = evidence
            self.cases[case] = dict(mapping_sha256=points[name]['mapping_sha256'],
                parent_mapping_sha256=HEAD_SHA256, positive_scale95=POSITIVE_SCALE95,
                parameters=deepcopy(self.point_parameters[name]), family=SCHEMA,
                representation='regional_sum', temporal=True, human_supervision_used=True)
        self._bound_cases = deepcopy(self.cases)
        self._check_runtime()

    def _check_parent(self):
        case = self.base.cases['source_0']
        if (self.task != '3class' or tuple(self.classes) != CLASSES
                or self.base.task != '3class' or tuple(self.base.classes) != CLASSES
                or self.base.manifest['identity'] != self.manifest['identity']
                or self.manifest['identity']['checkpoint_sha256'] != CHECKPOINT_SHA256
                or case['mapping_sha256'] != HEAD_SHA256
                or case['positive_scale95'] != POSITIVE_SCALE95
                or self.base.human_contexts['source_0']['ownTRAIN_signature_sha256'] != TRAIN_SIGNATURE):
            raise ValueError('Frozen parent SNN/head/context/scale changed')

    def _check_runtime(self):
        self._check_parent()
        if (mapping_identity(self.manifest) != self._aggregate_identity
                or self.manifest['parent'] != self._parent
                or self.point_parameters != self._bound_parameters
                or self.settings != self._bound_parameters
                or self.point_cases != {n: case_id(n) for n in self._bound_parameters}
                or self.case_points != {case: n for n, case in self.point_cases.items()}
                or self.cases != self._bound_cases
                or set(self.arrays) != set(self.cases)
                or self.base.cases['causal-kernel'] != self._bound_cases['causal-kernel']
                or self.base.arrays['source_0']['test_noisy'] is not self._raw
                or self._raw.flags.writeable):
            raise ValueError('Runtime mutation of a registered connection is forbidden')
        for name, case in self.point_cases.items():
            expected = self.manifest['points'][name]
            if (self.cases[case]['mapping_sha256'] != expected['mapping_sha256']
                    or self.cases[case]['parent_mapping_sha256'] != HEAD_SHA256
                    or self.cases[case]['positive_scale95'] != POSITIVE_SCALE95
                    or self.cases[case]['parameters'] != self._bound_parameters[name]
                    or self.arrays[case]['test_noisy'] is not self._point_arrays[case]
                    or self._point_arrays[case].flags.writeable):
                raise ValueError('Runtime point, identity, scale or evidence changed')

    def gain_hz(self, name, multiplier):
        self._check_runtime()
        if (name not in self.cases or type(multiplier) not in (int, float)
                or not np.isfinite(multiplier) or multiplier <= 0):
            raise ValueError('Declared case and positive frozen task-wide gain required')
        return 40. * float(multiplier) / self.cases[name]['positive_scale95']

    def evidence(self, name, item):
        self._check_runtime()
        if name == 'causal-kernel':
            return self.base.evidence(name, item)
        if name not in self.case_points or item['split'] != 'test_noisy':
            raise ValueError('Declared class-column case and noisy image required')
        index = item['index']
        if type(index) is not int or not 0 <= index < 540:
            raise ValueError('Image index outside the aligned capsule')
        sample = self.samples['test_noisy'][index]
        if any(item[n] != sample[n] for n in ('source_id', 'label', 'noise_level')):
            raise ValueError('Class-column image/source/class/noise alignment changed')
        return self.arrays[name]['test_noisy'][index].copy()


def batch_input(capsule, batch, cfg):
    """The original native transport with one explicitly declared column case."""
    from behavioral.research.connector_gpu import batch_input as original
    from .synaptic_image_capsule import split_circuit
    from decision.synaptic_precision import SynapticCircuit, mean_matched_schedule
    from decision.inputs import RateSchedule
    if not isinstance(capsule, ClassColumnEvidenceCapsule):
        raise TypeError('Typed frozen class-column capsule required')
    capsule._check_runtime()
    setting = batch['setting']; name = setting['evidence_case']
    if (cfg.n_choices != 3 or cfg.batch_size != 20 or cfg.dt_ms != .1
            or cfg.duration_ms != 3000. or cfg.stim_on_ms != 50. or cfg.stim_off_ms != 1050.
            or setting['window_ms'] != 1000. or setting['contrast'] != 1.
            or setting['gain'] != 16. or name not in capsule.cases
            or setting['mapping_sha256'] != capsule.cases[name]['mapping_sha256']):
        raise ValueError('Exact declared case, physical clock and neutral legacy gain/contrast required')
    physical, retained = split_circuit(setting['circuit'])
    expected = parent_circuit() if name in capsule.case_points else SynapticCircuit().to_dict()
    if physical.to_dict() != expected:
        raise ValueError('Frozen point intrinsic or visual replay circuit changed')
    neutral = deepcopy(batch); neutral['setting']['circuit'] = retained.to_dict()
    evidence, reference_gain, valid, returned, schedule = original(capsule, neutral, cfg)
    if returned.to_dict() != retained.to_dict():
        raise ValueError('Class-column transport changed retained physical parameters')
    divisor = physical.sensory_event_scale * physical.ampa_decay_ms / 2.
    gain = reference_gain / divisor
    schedule = mean_matched_schedule(RateSchedule(schedule), cfg, physical).rates_hz
    if (not np.isfinite(schedule).all() or np.any(schedule < 0)
            or float(schedule.max()) * cfg.dt_ms / 1000. > 1):
        raise ValueError('Invalid Hz/Bernoulli domain; never clip or synthesize spikes')
    controls = all('control' in batch['items'][slot] for slot in valid)
    applied = name in capsule.case_points and not controls
    point = capsule.case_points.get(name)
    audit = dict(spec=dict(evidence_case=name, mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=name in capsule.case_points, visual_TRAIN_only=name == 'causal-kernel',
        training_scope=TRAINING_SCOPE if name in capsule.case_points else 'unchanged_visual_TRAIN_replay_anchor',
        class_column_transfer_applied=applied,
        nominal_controls_are_direct_class_rates_bypassing_transfer=controls,
        controls_test_circuit_not_end_to_end_image_quality=controls,
        raw_human_records_included=False, human_response_targets_included=False,
        probabilities_used_as_sensory_input=False, per_image_normalization=False,
        parent_contrast_applied_once=applied,
        static_clean_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        parameters=deepcopy(capsule.point_parameters[point]) if applied else None,
        multipliers=multipliers(capsule.point_parameters[point]).tolist() if applied else None,
        registered_regularization=regularization(capsule.point_parameters[point]) if applied else None,
        parent_mapping_sha256=HEAD_SHA256 if name in capsule.case_points else None,
        maximum_rate_hz=float(schedule.max()),
        trials=[dict(slot=slot, **batch['items'][slot]) for slot in valid])
    return evidence, gain, valid, physical, schedule, audit
