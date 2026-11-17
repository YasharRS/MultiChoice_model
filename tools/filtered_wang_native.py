"""Bounded post-frozen class scaling and audited overlays for the native worker.

The frozen nonnegative evidence already includes the existing t11 contrast and
clean-TRAIN scale. This intervention is applied once, after those operations.
It is not a claim that a pre-contrast connector checkpoint has been retrained.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np


SCHEMA = "filtered_wang_post_frozen_class_scaling_v1"
STAGE = "post_frozen_nonnegative_evidence_class_scaling"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def gain_spec(coordinates, n_choices):
    require(n_choices in (3, 4), "Only the current three/four class models are supported")
    v = np.asarray(coordinates, dtype=np.float64)
    require(v.shape == (n_choices - 1,) and np.isfinite(v).all(), "Finite K-1 relative log gains required")
    u = np.r_[v, -v.sum()]
    require(np.max(np.abs(u)) <= .25 + 1e-12, "Every class log gain must lie within +/-0.25")
    return dict(schema=SCHEMA, stage=STAGE, coordinates=v.tolist(), class_log_gains=u.tolist(),
                multipliers=np.exp(u).tolist(), dependent="-sum(v)",
                controls="unchanged_nominal_evidence", anchors="unchanged_zero_vector",
                global_gain_fixed=True, clean_train_q95_fixed=True, image_or_noise_normalization=False)


def zero_gain_spec(n_choices):
    return gain_spec([0.] * (n_choices - 1), n_choices)


def validate_gain_spec(value, n_choices, *, zero=False):
    require(isinstance(value, dict) and value == gain_spec(value.get("coordinates"), n_choices),
            "Class scaling identity is missing or noncanonical")
    require(not zero or value == zero_gain_spec(n_choices), "Technical replay must use the zero vector")
    return value


def scale_data_evidence(evidence, spec):
    a = np.asarray(evidence)
    validate_gain_spec(spec, a.shape[-1])
    require(a.dtype == np.float64 and np.isfinite(a).all() and np.all(a >= 0.),
            "Frozen nonnegative float64 evidence required")
    result = a * np.asarray(spec["multipliers"], dtype=np.float64)
    require(np.isfinite(result).all() and np.all(result >= 0.), "Class scaling overflow")
    return result


def gain_identity(base_identity, spec, *, mode="data"):
    validate_gain_spec(spec, len(spec["class_log_gains"]))
    return digest(dict(schema=SCHEMA, base_identity=base_identity, class_gain_spec=spec, mode=mode))


def _replace(source, old, new, count=1):
    require(source.count(old) == count, "Audited worker source boundary changed: " + old[:70])
    return source.replace(old, new)


def worker_overlay(source):
    """Keep every original numerical/kinetic/replay gate; add explicit inputs."""
    source = _replace(source, "def digest(value):", "from tools.filtered_wang_native import (gain_identity, scale_data_evidence,\n"
                      "    validate_gain_spec, zero_gain_spec)\n\n\ndef digest(value):")
    source = _replace(source, '    capsule = load_capsule(job, code)\n',
                      '    capsule = load_capsule(job, code)\n    class_gain_spec = zero_gain_spec(cfg.n_choices)\n')
    source = _replace(source,
        '        key = batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol)\n',
        '        key = gain_identity(batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol), class_gain_spec, mode=mode)\n')
    source = _replace(source, '                evidence[slot] = capsule.evidence[item["index"]]\n',
        '                evidence[slot] = capsule.evidence[item["index"]]\n'
        '        if mode == "data":\n            evidence = scale_data_evidence(evidence, class_gain_spec)\n')
    source = _replace(source, '                            input_evidence=evidence, gain_hz=capsule.gain, **selected)\n',
        '                            input_evidence=evidence, gain_hz=capsule.gain,\n'
        '                            class_log_gains=np.asarray(class_gain_spec["class_log_gains"]),\n'
        '                            class_multipliers=np.asarray(class_gain_spec["multipliers"]), **selected)\n')
    source = _replace(source, '                     argument_receipt_sha256=sha(receipt), native_start=start, native_end=finish, **tags)\n',
        '                     argument_receipt_sha256=sha(receipt), native_start=start, native_end=finish,\n'
        '                     class_gain_spec=class_gain_spec, **tags)\n')
    source = _replace(source, '            parameters = SynapticCircuit.from_dict(command["parameters"])\n',
        '            class_gain_spec = validate_gain_spec(command.get("class_gain_spec"), cfg.n_choices, zero=command["mode"] == "anchor")\n'
        '            parameters = SynapticCircuit.from_dict(command["parameters"])\n')
    source = _replace(source, '        self.task = self.job["tasks"][0]\n',
        '        self.task = self.job["tasks"][0]\n        self.class_gain_spec = zero_gain_spec(int(self.task[0]))\n')
    source = _replace(source,
        '            write(folder / f"command-{n:05d}.json", dict(mode=mode, parameters=parameters, batches=group))\n',
        '            write(folder / f"command-{n:05d}.json", dict(mode=mode, parameters=parameters, batches=group,\n'
        '                  class_gain_spec=zero_gain_spec(int(self.task[0])) if mode == "anchor" else self.class_gain_spec))\n')
    compile(source, "audited_filtered_final_wang_kaggle_gpu.py", "exec")
    return source


def staged_overlay(source):
    source = _replace(source, 'class StagedNativeRunner(NativeRunner):',
        'from tools.filtered_wang_native import gain_identity\n\n\nclass StagedNativeRunner(NativeRunner):')
    old = '            key = batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol)'
    new = '            key = gain_identity(batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol), self.class_gain_spec, mode=mode)'
    # The two statements have different indentation; preserve the outer one.
    require(source.count('key = batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol)') == 2,
            "Staged batch identity boundary changed")
    source = source.replace('key = batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol)', new.strip())
    source = _replace(source,
        '        physical_id = activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"])',
        '        physical_id = gain_identity(activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"]), self.class_gain_spec)')
    source = _replace(source, 'trial_identity=trial_identity(parameters, self.geometry, protocol),',
        'trial_identity=gain_identity(trial_identity(parameters, self.geometry, protocol), self.class_gain_spec),\n'
        '                             class_gain_spec=self.class_gain_spec,')
    source = _replace(source, '                      image_ids=indices, geometry_sha256=self.geometry["geometry_sha256"], readouts=readouts)',
        '                      image_ids=indices, geometry_sha256=self.geometry["geometry_sha256"],\n'
        '                      class_gain_spec=self.class_gain_spec, readouts=readouts)')
    compile(source, "audited_filtered_staged_wang_native_runner.py", "exec")
    return source


def overlay_checks(base_repo):
    """CPU checks exercise exact production source transformations and identities."""
    from pathlib import Path
    repo = Path(base_repo)
    worker = worker_overlay((repo / "tools/final_wang_kaggle_gpu.py").read_text())
    staged = staged_overlay((repo / "tools/staged_wang_native_runner.py").read_text())
    checks = {}
    for k in (3, 4):
        a = np.arange(20 * 30 * k, dtype=np.float64).reshape(20, 30, k) / 10.
        z = zero_gain_spec(k)
        v = [.05] + [0.] * (k - 2)
        s = gain_spec(v, k)
        require(np.array_equal(scale_data_evidence(a, z), a), "Zero vector changed evidence bytes")
        require(np.array_equal(scale_data_evidence(a, s), a * np.exp(np.r_[v, -sum(v)])), "Scaling differs from registered rule")
        require(math.isclose(sum(s["class_log_gains"]), 0., abs_tol=1e-15), "Log gains do not sum to zero")
        require(gain_identity("base", z) != gain_identity("base", s), "Class scaling aliases a cached trace")
        require(gain_identity("base", s, mode="control") != gain_identity("base", z, mode="control"), "Control identity omits scaling request")
        checks[str(k)] = dict(zero_vector_bitwise=True, once_only_scaling=True, distinct_physical_and_control_keys=True)
    return dict(schema="filtered_wang_overlay_cpu_checks_v1", checks=checks,
                worker_sha256=hashlib.sha256(worker.encode()).hexdigest(),
                staged_sha256=hashlib.sha256(staged.encode()).hexdigest())
