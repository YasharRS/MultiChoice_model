"""Explicit new transfer input and an unchanged actual-parent technical replay."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import sha
from behavioral.research.class_shared_coupling_plan import PARENT_PHASE
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule, batch_input as transfer_input
from bridge.synaptic_image_capsule import batch_input as parent_input
from behavioral.research.dual_gpu import native_equal


def metadata_capsule(capsule, batch):
    return capsule.base if batch['phase']==PARENT_PHASE else capsule


def batch_input(capsule, batch, cfg):
    if not isinstance(capsule, ClassSharedEvidenceCapsule):
        raise TypeError('Explicit human-supervised shared transfer capsule required')
    if batch['phase']!=PARENT_PHASE:
        return transfer_input(capsule,batch,cfg)
    p=capsule.manifest['parent']; s=batch['setting']
    if (s['evidence_case']!=p['case'] or s['mapping_sha256']!=p['mapping_sha256']
            or s['contrast']!=p['contrast'] or s['circuit']!=p['circuit']
            or s['gain']!=(16. if cfg.n_choices==3 else 8.) or s['window_ms']!=1000.
            or any('control' in i or i['repeat']!=0 for i in batch['items'] if i is not None)):
        raise ValueError('The fixed parent replay must retain exact input/physical identity')
    e,gain,slots,physical,schedule,audit=parent_input(capsule.base,batch,cfg)
    audit=dict(audit,technical_fixed_parent_anchor=True,new_connection_applied=False,
               technical_replay_not_scored_or_counted_as_extra_repetition=True)
    return e,gain,slots,physical,schedule,audit


def compare_fixed_parent(reference, raw, evidence, gain):
    from decision.runner import _array_payload
    # The live collector returns nested rasters; the saved archive is numeric
    # and flat. Canonicalize explicitly rather than repeating the old mismatch.
    actual=_array_payload(raw)
    checks=native_equal(reference,actual)
    if (not checks['passed'] or not np.array_equal(reference['input_evidence'],evidence)
            or float(reference['gain_hz'])!=gain):
        raise ValueError('Fixed parent input/count/raster replay differs from actual saved parent')
    return checks


def verify_fixed_parent(raw,evidence,gain,job):
    root=Path(__file__).resolve().parents[2]; spec=job['parent_anchor']
    expected=f"validation_evidence/shared_coupling/{job['tasks'][0]}_parent.npz"
    path=(root/spec['relative_path']).resolve()
    if (spec['relative_path']!=expected or not path.is_relative_to(root)
            or spec['version']!=1 or type(spec['batch']) is not int or not spec['ref']
            or sha(path)!=spec['sha256']):
        raise ValueError('Bound exact-v1 parent anchor changed or escaped source')
    with np.load(path,allow_pickle=False) as z:reference={n:z[n] for n in z.files}
    checks=compare_fixed_parent(reference,raw,evidence,gain)
    return dict(status='verified',anchor_sha256=spec['sha256'],checks=checks,
        source_ref=spec['ref'],source_version=1,source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)
