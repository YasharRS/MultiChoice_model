"""Portable human-TRAIN-supervised heads, without observations or targets.

The original visual-only capsule remains intact next to this directory. Its
guards are not bypassed: a different schema explicitly describes these heads.
"""
from pathlib import Path
import json
import numpy as np
from .data import sha256
from .frozen_case_capsule import FrozenCaseEvidenceCapsule


class HumanBridgeEvidenceCapsule:
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        self.root = Path(root).resolve()
        if self.root.name != 'human_evidence' or sha256(self.root/'manifest.json') != manifest_sha256:
            raise ValueError('Exact, separate human-supervised capsule required')
        m = json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        if (m['schema'] != 'human_TRAIN_supervised_spike_evidence_v1' or m['task'] != task
                or m['raw_human_records_included'] or m['human_response_targets_included']
                or m['SNN_training'] or not m['human_supervision_used']
                or m['reference_directory'] != 'evidence_inputs'):
            raise ValueError('Wrong or misleading human-supervised training scope')
        self.base = FrozenCaseEvidenceCapsule(self.root.parent/'evidence_inputs',
            m['reference_manifest_sha256'], task, checkpoint_sha256)
        if m['identity'] != self.base.manifest['identity'] or m['classes'] != list(self.base.classes):
            raise ValueError('Frozen SNN, activation or class order changed')
        self.task, self.classes, self.samples = task, self.base.classes, self.base.samples
        self.manifest = m
        self.cases = dict(self.base.cases)
        self.arrays = dict(self.base.arrays)
        self.human_contexts = m['contexts']
        if not self.human_contexts or 'causal-kernel' in self.human_contexts:
            raise ValueError('Distinct explicit human contexts required')
        for name, record in self.human_contexts.items():
            if (name not in ('source_0','source_1','source_2','source_3','source_4',
                    'subject_0','subject_1','subject_2','subject_3','subject_4')
                    or not record['independently_TRAIN_gate_qualified']
                    or record['held_responses_used_for_learning']
                    or record['bias'] or record['output'] != 'relu_causal_linear_head'
                    or record['normalized_probabilities_are_sensory_input']):
                raise ValueError('Unqualified, biased or outcome-contaminated head')
            scale = record['positive_scale95']
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('One positive clean visual TRAIN scale required')
            weight = np.load(self.bound(record['head_path'], record['mapping_sha256']), allow_pickle=False)
            if (weight.shape != (256,len(self.classes)) or weight.dtype != np.float64
                    or not np.isfinite(weight).all()):
                raise ValueError('Wrong full-precision fixed-basis head')
            path = self.bound(record['evidence_path'], record['evidence_sha256'])
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != {'evidence','labels','noise','source_ids'}:
                    raise ValueError('Only model evidence/stimulus metadata may be transported')
                e, labels, noise, sources = (z[k].copy() for k in ('evidence','labels','noise','source_ids'))
            rows = self.samples['test_noisy']; n = len(rows)
            if (e.shape != (n,30,len(self.classes)) or e.dtype != np.float64 or not np.isfinite(e).all()
                    or np.any(e < 0) or labels.shape != (n,) or noise.shape != (n,) or sources.shape != (n,)):
                raise ValueError('Wrong causal evidence geometry/precision')
            if any(int(labels[i]) != row['label'] or float(noise[i]) != row['noise_level']
                    or str(sources[i]) != row['source_id'] for i,row in enumerate(rows)):
                raise ValueError('Human-head image/class/noise order changed')
            e.setflags(write=False)
            self.arrays[name] = {'test_noisy': e}
            self.cases[name] = dict(record, family='human_TRAIN_supervised_causal_RFF_head',
                representation='regional_sum', temporal=True, human_supervision_used=True)

    def bound(self, relative, digest):
        path = (self.root/relative).resolve()
        if not path.is_relative_to(self.root) or path == self.root or sha256(path) != digest:
            raise ValueError('Changed or unsafe human-head payload')
        return path

    def gain_hz(self, name, multiplier):
        if name not in self.cases or not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('Valid frozen task-wide gain required')
        return 40.*float(multiplier)/self.cases[name]['positive_scale95']

    def evidence(self, name, item):
        if name == 'causal-kernel':
            return self.base.evidence(name, item)
        if name not in self.human_contexts or item['split'] != 'test_noisy':
            raise ValueError('This human control covers presented noisy stimuli only')
        i = item['index']
        if type(i) is not int or not 0 <= i < len(self.samples['test_noisy']):
            raise ValueError('Sensory index outside the aligned capsule')
        sample = self.samples['test_noisy'][i]
        if any(item[k] != sample[k] for k in ('source_id','label','noise_level')):
            raise ValueError('Stimulus identity changed')
        return self.arrays[name]['test_noisy'][i].copy()


def batch_input(capsule, batch, cfg):
    from behavioral.research.connector_gpu import batch_input as original
    if cfg.batch_size != 20 or cfg.dt_ms != .1 or cfg.duration_ms != 3000. or cfg.stim_off_ms != 1050.:
        raise ValueError('Original full-circuit clock required')
    e, gain, valid, parameters, schedule = original(capsule, batch, cfg)
    name = batch['setting']['evidence_case']
    maximum = float(e.max()*gain)
    if maximum*.0001 > 1:
        raise ValueError('Human evidence exceeds native Poisson probability domain')
    audits = [dict(slot=s, source_id=item['source_id'], index=item.get('index'),
        control=item.get('control'), mapping_sha256=capsule.cases[name]['mapping_sha256'],
        human_head_applied=name != 'causal-kernel' and 'control' not in item)
        for s,item in enumerate(batch['items']) if item is not None]
    return e, gain, valid, parameters, schedule, dict(spec=dict(evidence_case=name,
        mapping_sha256=capsule.cases[name]['mapping_sha256']), trials=audits,
        maximum_rate_hz=maximum, human_supervision_used=name != 'causal-kernel',
        raw_human_records_included=False, image_normalization=False, neural_equations_changed=False)
