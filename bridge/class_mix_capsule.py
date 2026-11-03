"""Explicit human-ownTRAIN global post-ReLU mixing of frozen visual evidence."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from bridge.data import sha256
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.nmda_charge import ExtendedCircuit

NAME = 'class-mix-source0'


def apply_matrix(evidence, matrix):
    e, m = np.asarray(evidence), np.asarray(matrix)
    if (e.shape[-1] != 4 or m.shape != (4, 4) or m.dtype != np.float64
            or not np.isfinite(e).all() or not np.isfinite(m).all()
            or np.any(e < 0) or np.any(m < 0)
            or not np.allclose(m.sum(1), 1., rtol=0, atol=1e-9)):
        raise ValueError('Finite nonnegative raw evidence and global row-stochastic matrix required')
    result = e @ m
    if not np.allclose(result.sum(-1), e.sum(-1), rtol=1e-12, atol=1e-8):
        raise ValueError('Global class mixing changed total sensory activity')
    return result


class EvidenceCapsule:
    """Keep the original visual-only capsule guards intact and scope explicit."""
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        self.root = Path(root).resolve()
        path = self.root / 'manifest.json'
        if self.root.name != 'class_mix_evidence' or sha256(path) != manifest_sha256:
            raise ValueError('Exact separate class-mix manifest required')
        m = json.loads(path.read_text(encoding='utf-8'))
        if (m['schema'] != 'human_ownTRAIN_post_ReLU_class_mix_v29'
                or task != '4class' or m['task'] != task or m['context'] != 'source_0'
                or m['reference_directory'] != 'evidence_inputs'
                or not m['human_supervision_used'] or m['raw_human_records_included']
                or m['human_response_targets_included'] or m['SNN_training']
                or m['held_human_outcomes_used'] or m['native_effect_verified']):
            raise ValueError('Wrong or misleading class-mix supervision/proposal scope')
        self.base = FrozenCaseEvidenceCapsule(self.root.parent / 'evidence_inputs',
            m['reference_manifest_sha256'], task, checkpoint_sha256)
        if (m['identity'] != self.base.manifest['identity']
                or m['classes'] != list(self.base.classes)
                or m['upstream_visual_mapping_sha256'] != self.base.cases['causal-kernel']['mapping_sha256']
                or m['fixed_scale95'] != self.base.cases['causal-kernel']['positive_scale95']):
            raise ValueError('Frozen SNN/visual head/class order/cleanTRAIN scale changed')
        path = self.bound(m['matrix_path'], m['matrix_sha256'])
        self.matrix = np.load(path, allow_pickle=False)
        apply_matrix(np.zeros((1, 30, 4)), self.matrix)
        self.matrix.setflags(write=False)
        proof = json.loads(self.bound('training_scope.json', m['training_scope_sha256']).read_text())
        if (proof['schema'] != 'sanitized_ownTRAIN_class_mix_numerical_proof_v29'
                or proof['matrix_sha256'] != m['matrix_sha256']
                or proof['original_ownTRAIN_signature'] != m['original_ownTRAIN_signature']
                or not proof['independent_CPU_numerics_verified']
                or proof['human_response_targets_included'] or proof['raw_human_records_included']
                or proof['native_fit_accepted'] or proof['context'] != 'source_0'):
            raise ValueError('Independently reviewed human-TRAIN matrix scope missing')
        self.manifest, self.task = m, task
        self.classes, self.samples = self.base.classes, self.base.samples
        self.cases = dict(self.base.cases)
        self.cases[NAME] = dict(family='human_ownTRAIN_global_post_ReLU_class_mix',
            representation='regional_sum', temporal=True, mapping_sha256=m['matrix_sha256'],
            upstream_visual_mapping_sha256=m['upstream_visual_mapping_sha256'],
            positive_scale95=m['fixed_scale95'], human_supervision_used=True,
            original_ownTRAIN_signature=m['original_ownTRAIN_signature'])

    def bound(self, relative, digest):
        p = (self.root / relative).resolve()
        if p == self.root or not p.is_relative_to(self.root) or sha256(p) != digest:
            raise ValueError('Changed or unsafe class-mix evidence file')
        return p

    def gain_hz(self, name, multiplier):
        if name not in self.cases or not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('One finite positive task-wide gain required')
        return 40. * float(multiplier) / self.manifest['fixed_scale95']

    def evidence(self, name, item):
        e = self.base.evidence('causal-kernel', item)
        if name == 'causal-kernel':
            return e
        if name != NAME or item['split'] != 'test_noisy':
            raise ValueError('Human-trained pilot covers declared presented noisy images only')
        return apply_matrix(e, self.matrix)


def batch_input(capsule, batch, cfg):
    from behavioral.research.connector_gpu import batch_input as retained
    from decision.extended import ExtendedCircuit as RetainedCircuit
    if (type(capsule) is not EvidenceCapsule or cfg.n_choices != 4
            or cfg.batch_size != 20 or cfg.dt_ms != .1 or cfg.duration_ms != 3000.
            or cfg.stim_off_ms != 1050. or batch['setting']['contrast'] != 1.
            or batch['setting']['gain'] != 8. or batch['setting']['window_ms'] != 1000.
            or batch['setting']['circuit'] != ExtendedCircuit().to_dict()):
        raise ValueError('This proposal changes only the declared global connector matrix')
    neutral = deepcopy(batch)
    neutral['setting']['circuit'] = RetainedCircuit().to_dict()
    e, gain, slots, parameters, schedule = retained(capsule, neutral, cfg)
    if parameters.to_dict() != RetainedCircuit().to_dict() or schedule.max() * .0001 > 1:
        raise ValueError('Unchanged physical parameters/valid Poisson Hz required')
    name = batch['setting']['evidence_case']
    human = name == NAME
    audit = dict(spec=dict(evidence_case=name, mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=human, visual_TRAIN_only=not human,
        raw_human_records_included=False, human_response_targets_included=False,
        human_probabilities_used_as_rates=False, per_image_normalization=False,
        static_visual_TRAIN_q95=capsule.manifest['fixed_scale95'],
        upstream_visual_mapping_sha256=capsule.manifest['upstream_visual_mapping_sha256'],
        input_program='frozen_visual_ReLU_then_global_nonnegative_class_mix_then_original_schedule',
        trials=[dict(slot=slot, matrix_applied=human and 'control' not in batch['items'][slot],
                     **batch['items'][slot]) for slot in slots])
    return e, gain, slots, ExtendedCircuit(), schedule, audit
