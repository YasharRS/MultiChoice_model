"""Portable stimulus-only evidence for the Goal38 fixed-head comparisons."""

import json
from pathlib import Path

import numpy as np

from behavioral.pilot.common import fingerprint
from .data import sha256


SCHEMA = 'goal38_descriptive_native_evidence_v1'
CASE = 'descriptive_shared_head'
REFERENCE_CASE = 'protected_reference'
WINDOW = (50., 1050.)
TASKS = {
    '3class': (('cow', 'dog', 'horse'), 540, 16., .25, 1.0730018794008156),
    '4class': (('car', 'cow', 'cup', 'pear'), 720, 8., 1., 1.1304641207245285),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


class DescriptiveNativeEvidence:
    """Serve hash-bound per-bin raw evidence with the original static gain."""

    def __init__(self, root, manifest_sha256, task):
        self.root = Path(root).resolve(strict=True)
        path = self.root / 'manifest.json'
        require(sha256(path) == manifest_sha256, 'Descriptive stimulus manifest changed')
        manifest = json.loads(path.read_bytes())
        classes, count, gain, contrast, scale = TASKS[task]
        require(manifest['schema'] == SCHEMA and manifest['task'] == task
                and tuple(manifest['classes']) == classes and manifest['stimulus_count'] == count
                and manifest['gain_multiplier'] == gain and manifest['contrast'] == contrast
                and manifest['visual_scale95'] == scale and tuple(manifest['input_window_ms']) == WINDOW
                and manifest['full_corpus_descriptive_scope'] is True
                and manifest['raw_human_rows_included'] is False
                and manifest['human_response_targets_included'] is False
                and manifest['normalized_probabilities_are_sensory_input'] is False,
                'Invalid descriptive sensory provenance')
        mapping = [manifest[name] for name in ('reference_mapping_sha256', 'candidate_mapping_sha256',
                                               'frozen_checkpoint_sha256', 'frozen_rff_mapping_sha256')]
        require(mapping[0] != mapping[1]
                and all(len(value) == 64 and set(value) <= set('0123456789abcdef') for value in mapping),
                'Explicit distinct frozen/learned sensory identities required')
        payload = self.root / 'evidence.npz'
        require(sha256(payload) == manifest['evidence_sha256'], 'Stimulus evidence archive changed')
        with np.load(payload, allow_pickle=False) as data:
            require(set(data.files) == {'indices', 'source_ids', 'labels', 'noise',
                                        'reference_raw_evidence', 'candidate_raw_evidence'},
                    'Only actual stimulus metadata and raw evidence belong in the archive')
            indices, source_ids, labels, noise = (data[name] for name in ('indices','source_ids','labels','noise'))
            reference, candidate = (data[name] for name in ('reference_raw_evidence','candidate_raw_evidence'))
        k = len(classes)
        require(indices.dtype == np.int64 and np.array_equal(indices, np.arange(count))
                and source_ids.shape == labels.shape == noise.shape == (count,)
                and source_ids.dtype.kind == 'U' and labels.dtype.kind in 'iu'
                and np.all((labels >= 0) & (labels < k))
                and set(noise.tolist()) == {.68, .74, .8, .86, .92}
                and reference.shape == candidate.shape == (count, 30, k)
                and all(value.dtype == np.float64 and np.isfinite(value).all() and np.all(value >= 0.)
                        for value in (reference, candidate)), 'Invalid raw stimulus evidence geometry or domain')
        samples = [dict(source_id=str(source), label=int(label), noise_level=float(level))
                   for source, label, level in zip(source_ids, labels, noise, strict=True)]
        require(len({(row['source_id'], row['noise_level']) for row in samples}) == count
                and all(row['source_id'].split('/', 1)[0] == classes[row['label']] for row in samples)
                and fingerprint(samples) == manifest['stimulus_identity_sha256'],
                'Image, class and noise identity changed')
        self.manifest, self.classes = manifest, classes
        self.samples = {'test_noisy': samples}
        self.cases = {
            REFERENCE_CASE: dict(mapping_sha256=mapping[0], positive_scale95=scale, representation='regional_first_spike_RFF256'),
            CASE: dict(mapping_sha256=mapping[1], positive_scale95=scale, representation='regional_first_spike_RFF256'),
        }
        self._raw = {REFERENCE_CASE: reference, CASE: candidate}
        for evidence in self._raw.values():
            evidence.setflags(write=False)

    def gain_hz(self, name, gain):
        require(name in self.cases and gain == self.manifest['gain_multiplier'],
                'One protected gain and q95 per task required')
        return 40. * gain / self.manifest['visual_scale95']

    def evidence(self, name, item):
        index = item['index']
        require(name in self._raw and item['split'] == 'test_noisy' and type(index) is int
                and 0 <= index < len(self.samples['test_noisy']), 'Unexpected sensory case or stimulus index')
        expected = self.samples['test_noisy'][index]
        require(all(item[key] == expected[key] for key in ('source_id','label','noise_level')),
                'Native plan and raw image evidence are misaligned')
        return self._raw[name][index].copy()
