"""Explicit human-TRAIN head interface for the protected K3 incumbent.

This is a different training scope from the visual-only Wang BO capsule. The
original visual-only guards are retained. Only the frozen source_0 head and
the visual replay anchor can pass this initial, separately registered pilot.
"""
from copy import deepcopy
import numpy as np
from .human_bridge_capsule import HumanBridgeEvidenceCapsule
from .wang_bo_capsule_v2 import MeanPreservingEvidence
from behavioral.research.connector_gpu import batch_input as preserved_batch_input

HEAD_SHA256 = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'


class EvidenceCapsule(HumanBridgeEvidenceCapsule):
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        super().__init__(root, manifest_sha256, task, checkpoint_sha256)
        if (task != '3class' or tuple(self.classes) != ('cow', 'dog', 'horse')
                or self.cases['source_0']['mapping_sha256'] != HEAD_SHA256):
            raise ValueError('Exact independently reviewed source_0 human-TRAIN head required')
        self.cases = {n: self.cases[n] for n in ('causal-kernel', 'source_0')}
        self.arrays = {n: self.arrays[n] for n in self.cases}
        self.human_contexts = {'source_0': self.human_contexts['source_0']}


def batch_input(capsule, batch, cfg):
    name = batch['setting']['evidence_case']
    if (not isinstance(capsule, EvidenceCapsule) or name not in ('causal-kernel', 'source_0')
            or cfg.n_choices != 3 or cfg.batch_size != 20 or cfg.dt_ms != .1
            or cfg.duration_ms != 3000. or cfg.stim_on_ms != 50. or cfg.stim_off_ms != 1050.
            or batch['setting']['window_ms'] != 1000.):
        raise ValueError('Registered full-circuit incumbent input clock and training scope required')
    view = MeanPreservingEvidence(capsule, batch['setting']['contrast'])
    neutral = deepcopy(batch)
    neutral['setting']['contrast'] = 1.
    e, gain, valid, parameters, schedule = preserved_batch_input(view, neutral, cfg)
    if (not np.isfinite(e).all() or np.any(e < 0) or np.any(schedule < 0)
            or e.max()*gain*cfg.dt_ms/1000 > 1):
        raise ValueError('Invalid Hz/Bernoulli domain; never clip or fabricate spikes')
    audit = dict(spec=dict(evidence_case=name, mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=name == 'source_0', visual_TRAIN_only=name == 'causal-kernel',
        raw_human_records_included=False, human_response_targets_included=False,
        probabilities_used_as_sensory_input=False, per_image_normalization=False,
        static_clean_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        input_program='human_TRAIN_incumbent_mean_preserving_evidence_to_native_Hz_v29',
        trials=[dict(slot=slot, **batch['items'][slot]) for slot in valid])
    return e, gain, valid, parameters, schedule, audit
