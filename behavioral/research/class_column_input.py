"""Typed class-column input; preserve visual and exact t11 parent anchors."""
from pathlib import Path
import numpy as np

from behavioral.pilot.common import sha
from behavioral.research.class_column_plan import PARENT_PHASE, CENTER_PHASE, PROBE_PHASE
from behavioral.research.class_shared_coupling_input import compare_fixed_parent


def metadata_capsule(capsule, batch):
    return capsule.base if batch['phase'] == PARENT_PHASE else capsule


def batch_input(capsule, batch, cfg):
    from bridge.class_column_capsule import ClassColumnEvidenceCapsule, batch_input as typed_input
    from bridge.synaptic_image_capsule import batch_input as parent_input
    if not isinstance(capsule, ClassColumnEvidenceCapsule):
        raise TypeError('A separately declared aggregate class-column capsule is required')
    if batch['phase'] != PARENT_PHASE:
        result = typed_input(capsule, batch, cfg)
        if batch['phase'] in (CENTER_PHASE, PROBE_PHASE):
            result = (*result[:5], dict(result[5], technical_image_adapter_probe=True,
                technical_replay_not_scored_or_counted_as_extra_repetition=True,
                technical_probe_kind='center_exact_parent' if batch['phase'] == CENTER_PHASE else 'nonzero_input_reconstruction'))
        return result
    p = capsule.manifest['parent']; s = batch['setting']
    if (s['evidence_case'] != p['case'] or s['mapping_sha256'] != p['mapping_sha256']
            or s['contrast'] != .25 or s['circuit'] != p['circuit']
            or s['gain'] != 16. or s['window_ms'] != 1000.
            or any('control' in i or i['repeat'] != 0 for i in batch['items'] if i is not None)):
        raise ValueError('Fixed t11 replay must retain exact sensory/physical identity')
    e, gain, slots, physical, schedule, audit = parent_input(capsule.base, batch, cfg)
    audit = dict(audit, technical_fixed_parent_anchor=True, new_connection_applied=False,
        technical_replay_not_scored_or_counted_as_extra_repetition=True)
    return e, gain, slots, physical, schedule, audit


def verify_fixed_parent(raw, evidence, gain, job):
    root = Path(__file__).resolve().parents[2]; spec = job['parent_anchor']
    expected = 'validation_evidence/class_column/3class_t11_parent.npz'
    path = (root/spec['relative_path']).resolve()
    if (spec['relative_path'] != expected or not path.is_relative_to(root)
            or spec['version'] != 1 or type(spec['batch']) is not int or not spec['ref']
            or sha(path) != spec['sha256']):
        raise ValueError('Bound exact t11 parent fixture changed or escaped source')
    with np.load(path, allow_pickle=False) as z:
        reference = {name: z[name] for name in z.files}
    checks = compare_fixed_parent(reference, raw, evidence, gain)
    return dict(status='verified', anchor_sha256=spec['sha256'], checks=checks,
        source_ref=spec['ref'], source_version=1, source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)


def verify_typed_center(raw, evidence, gain, job):
    proof = verify_fixed_parent(raw, evidence, gain, job)
    return dict(proof, typed_zero_log_gain_center_equals_parent=True,
        cached_image_paths_reused_as_data=0)
