"""Dedicated K3 rank-one DATA routing over the unchanged full native worker.

This module supplies checked worker/staged overlays and CPU input contracts. It
does not submit jobs, collect neural outputs, score behavior or qualify a head.
The original capsule still supplies every technical anchor and nominal control.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from tools.filtered_wang_native import (
    digest, gain_spec, require, scale_data_evidence, validate_gain_spec, zero_gain_spec,
    worker_overlay as class_worker_overlay, staged_overlay as class_staged_overlay,
)

REQUEST_SCHEMA = "shared_K3_connector_native_R3_request_v1"
MODE = "bounded_shared_rank_one_K3_R3"
REQUEST_FILE = "shared_K3_connector_request.json"
ASSET_FILE = "candidate_evidence.npy"
ROLES = ("reference", "candidate")
REQUEST_FIELDS = {"schema", "task", "mode", "accepted", "repeat_ids", "roles", "input_identity",
    "input_identity_sha256", "paired_plan_sha256", "geometry_sha256", "protocol_sha256",
    "registration_sha256", "ref", "version_number"}
INPUT_FIELDS = {"schema", "task", "base_head", "basis", "feature_array", "direction", "candidate_head",
    "candidate_evidence", "original_technical_evidence", "candidate_evidence_canonical_float64_C_order_sha256",
    "candidate_head_canonical_float64_C_order_sha256", "original_index_canonical_int64_sha256", "paired_plan",
    "class_gain_spec", "intrinsic_parameters", "geometry", "native_protocol", "static_q95", "global_gain",
    "gain_hz", "contrast", "DT_slope", "DT_offset_s"}
SHA_FIELDS = {"base_head", "basis", "feature_array", "direction", "candidate_head", "candidate_evidence",
    "original_technical_evidence", "candidate_evidence_canonical_float64_C_order_sha256",
    "candidate_head_canonical_float64_C_order_sha256", "original_index_canonical_int64_sha256", "paired_plan"}
FIXED = dict(base_head="9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591",
    basis="5ffa78db6547a7ff901ca5dfc5dcf4091ecf6da2a2b2f945a61b69ef8ea50d67",
    feature_array="7b1e0188b1ee8a74292cafeafbe7d6566f64ceb7aa9d9a0d5e83a64b735f1316",
    original_technical_evidence="c19f5eeaa1ccffc70590ff37f0ab030d61d41593ac922f40011fb306192d298d",
    original_index_canonical_int64_sha256="5abd87dd8f22d8c636fd07bde2e1de3303027bc4ac6a0e36acd86e3dad68a21c")
SOURCES = {
    "worker": ("1daa86b3ffa0fc0245e82c6888811c48183f2a07e6903955ef56526e936fc06c",
               "1d4980a6c6dc141b4983b22a6dbe29d1563694fb711fe29d15b22f3635e97312"),
    "staged": ("e43c8a66d6733a2ded727de93272839ee15ab1246b8a4f5db22fe8b86c09f049",
               "e480f38424b24b0e007154f56a85c0f46d593751896ac5fce27c04fcdfdb2688"),
}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def array_sha256(array):
    array = np.asarray(array)
    require(array.dtype == np.float64 and array.shape == (540, 30, 3)
            and np.isfinite(array).all() and np.all(array >= 0.), "Full finite nonnegative float64 K3 evidence required")
    return _sha(array.tobytes(order="C"))


def validate_request(request):
    from decision.synaptic_precision import SynapticCircuit
    from behavioral.research.roshan_native_protocol import make_protocol
    require(isinstance(request, dict) and set(request) == REQUEST_FIELDS
            and request["schema"] == REQUEST_SCHEMA and request["task"] == "3class"
            and request["mode"] == MODE and request["accepted"] is False
            and request["repeat_ids"] == [0, 1, 2] and all(type(r) is int for r in request["repeat_ids"])
            and request["roles"] == list(ROLES) and type(request["version_number"]) is int
            and request["version_number"] == 1 and isinstance(request["ref"], str)
            and re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", request["ref"]),
            "One explicit private-v1 K3 rank-one R3 reference/candidate input contract required")
    identity = request["input_identity"]
    require(isinstance(identity, dict) and set(identity) == INPUT_FIELDS
            and identity["schema"] == "prospective_shared_K3_rank_one_native_input_identity_v1"
            and identity["task"] == "3class" and digest(identity) == request["input_identity_sha256"]
            and all(isinstance(identity[x], str) and re.fullmatch(r"[a-f0-9]{64}", identity[x]) for x in SHA_FIELDS)
            and all(identity[name] == value for name, value in FIXED.items())
            and isinstance(request["registration_sha256"], str)
            and re.fullmatch(r"[a-f0-9]{64}", request["registration_sha256"]),
            "Exact current input/head/basis identity and prospective registration hash required")
    protocol = make_protocol(threshold_hz=25., rate_dose="preserve_expected_events",
                             positive_control="preferred_240_hz_rivals_40_hz")
    geometry = identity["geometry"]
    params = SynapticCircuit().to_dict()
    expected_geometry = dict(schema="sized_wang_native_geometry_v1", task="3class", total_neurons=3000, center=params)
    expected_geometry["geometry_sha256"] = digest(expected_geometry)
    require(identity["intrinsic_parameters"] == params and geometry == expected_geometry
            and identity["native_protocol"] == protocol
            and request["geometry_sha256"] == geometry["geometry_sha256"]
            and request["protocol_sha256"] == protocol["protocol_sha256"]
            and request["paired_plan_sha256"] == identity["paired_plan"]
            and identity["class_gain_spec"] == gain_spec([0., .05], 3)
            and identity["static_q95"] == 1.0730018794008156 and identity["global_gain"] == 16.
            and identity["gain_hz"] == 596.4574827747628 and identity["contrast"] == .25
            and identity["DT_slope"] == 1. and identity["DT_offset_s"] == .59814051609296,
            "Frozen theta0, class gains, full geometry, 500-ms preserved dose, decoder or clock changed")
    return request


@dataclass(frozen=True)
class HeadInputs:
    request: dict
    candidate: np.ndarray


def load_inputs(code, capsule, job, geometry, protocol, plan):
    """Read only the declared candidate asset; authenticate the original capsule."""
    code = Path(code).resolve()
    request = validate_request(json.loads((code/REQUEST_FILE).read_text(encoding="utf-8")))
    identity = request["input_identity"]
    require(job["tasks"] == ["3class"] and geometry == identity["geometry"]
            and protocol == identity["native_protocol"] and digest(plan) == request["paired_plan_sha256"]
            and capsule.gain == identity["gain_hz"], "Candidate input changed the original job, plan, geometry or gain")
    source = (code/job["descriptive_evidence"]["relative_directory"]).resolve()
    require(source.is_relative_to(code), "Original capsule path escaped the pinned source")
    manifest = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    original = source/"evidence.npz"
    require(manifest["evidence_sha256"] == identity["original_technical_evidence"] == _sha(original.read_bytes()),
            "The original technical evidence file changed")
    with np.load(original, allow_pickle=False) as archive:
        require(set(archive.files) == {"index", "input_evidence", "gain_hz"}
                and archive["index"].dtype == np.int64 and np.array_equal(archive["index"], np.arange(540))
                and _sha(archive["index"].tobytes(order="C")) == identity["original_index_canonical_int64_sha256"]
                and array_sha256(archive["input_evidence"]) == array_sha256(capsule.evidence)
                and np.array_equal(archive["input_evidence"], capsule.evidence)
                and archive["gain_hz"].shape == () and float(archive["gain_hz"]) == capsule.gain,
                "Original evidence/index/gain is not the unchanged technical capsule")
    data = (code/ASSET_FILE).read_bytes()
    require(_sha(data) == identity["candidate_evidence"], "Candidate evidence file changed")
    candidate = np.load(BytesIO(data), allow_pickle=False)
    require(isinstance(candidate, np.ndarray)
            and array_sha256(candidate) == identity["candidate_evidence_canonical_float64_C_order_sha256"]
            and not np.array_equal(candidate, capsule.evidence), "Candidate evidence array changed or duplicates reference")
    candidate.setflags(write=False)
    return HeadInputs(request, candidate)


def validate_role(role, *, mode="data"):
    require((mode == "anchor" and role == "technical-anchor")
            or (mode in ("data", "control") and role in ROLES), "Unknown head role or technical mode")
    return role


def head_identity(base_identity, request, role, *, mode="data"):
    validate_request(request)
    validate_role(role, mode=mode)
    if mode == "anchor":
        return base_identity
    return digest(dict(schema="shared_K3_rank_one_physical_input_identity_v1", base_identity=base_identity,
                       intervention_sha256=digest(request), head_role=role, mode=mode))


def proof_metadata(request, role, mode):
    validate_role(role, mode=mode)
    anchor = mode == "anchor"
    identity = request["input_identity"]
    return dict(head_role=role, head_intervention_sha256=None if anchor else digest(request),
        head_input_identity_sha256=None if anchor else request["input_identity_sha256"],
        head_DATA_applied=bool(mode == "data" and role == "candidate"),
        head_candidate_evidence_file_sha256=None if anchor else identity["candidate_evidence"],
        head_candidate_evidence_array_sha256=None if anchor else identity["candidate_evidence_canonical_float64_C_order_sha256"],
        input_role="original_technical_anchor" if anchor else "nominal_technical_fixture" if mode == "control" else role+"_DATA")


def raw_metadata(request, role, mode):
    return {name: np.asarray("" if value is None else value) for name, value in proof_metadata(request, role, mode).items()}


def route_evidence(mode, original, index, role, inputs):
    """Select a pre-class-scaling row, leaving anchors and nominal controls alone."""
    validate_role(role, mode=mode)
    require(mode != "control", "Nominal controls must use the unchanged native control constructor")
    require(type(index) is int and 0 <= index < 540, "Unknown original stimulus index")
    row = np.asarray(original)
    require(row.dtype == np.float64 and row.shape == (30, 3) and np.isfinite(row).all() and np.all(row >= 0.),
            "Original technical row changed")
    return inputs.candidate[index] if mode == "data" and role == "candidate" else row


def configure_role(runner, role):
    validate_role(role)
    request = validate_request(runner.head_inputs.request)
    runner.head_role = role
    runner.class_gain_spec = request["input_identity"]["class_gain_spec"]
    return role


def validate_command(request, role, mode, parameters, spec):
    validate_request(request)
    validate_role(role, mode=mode)
    validate_gain_spec(spec, 3, zero=mode == "anchor")
    require(parameters == request["input_identity"]["intrinsic_parameters"]
            and (mode == "anchor" or spec == request["input_identity"]["class_gain_spec"]),
            "Rank-one input stage must keep the original theta0 and exactly one fixed class scaling")


def validate_stage(request, role, spec, parameters, repeats, phase, thresholds):
    validate_command(request, role, "data", parameters, spec)
    require(list(repeats) == [0, 1, 2] and all(type(r) is int for r in repeats)
            and phase == "all" and list(thresholds) == [25.], "Only full540 matched R3 strict25-Hz DATA is registered")


def _replace(source, old, new, count=1):
    require(source.count(old) == count, "Checked rank-one native source boundary changed: "+old[:85])
    return source.replace(old, new)


def _class_source(source, kind):
    actual = _sha(source.encode())
    pristine, transformed = SOURCES[kind]
    require(actual in (pristine, transformed), "Only exact approved pristine/class-support source is eligible")
    if actual == pristine:
        source = (class_worker_overlay if kind == "worker" else class_staged_overlay)(source)
    require(_sha(source.encode()) == transformed, "Frozen class-support transform changed")
    return source


def worker_overlay(source):
    source = _class_source(source, "worker")
    source = _replace(source, "def digest(value):", "from tools.shared_rank_one_wang_native import (load_inputs, route_evidence, head_identity,\n"
        "    validate_role, validate_command, raw_metadata, proof_metadata)\n\n\ndef digest(value):")
    source = _replace(source, "    capsule = load_capsule(job, code)\n",
        "    capsule = load_capsule(job, code)\n"
        "    head_inputs = load_inputs(code, capsule, job, geometry, protocol, read(code / 'paired_plan.json'))\n"
        "    head_role = 'technical-anchor'\n")
    source = _replace(source, '        key = gain_identity(batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol), class_gain_spec, mode=mode)',
        '        key = head_identity(gain_identity(batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol), class_gain_spec, mode=mode), head_inputs.request, head_role, mode=mode)')
    source = _replace(source, '                evidence[slot] = capsule.evidence[item["index"]]',
        '                evidence[slot] = route_evidence(mode, capsule.evidence[item["index"]], item["index"], head_role, head_inputs)')
    source = _replace(source, '                            class_log_gains=np.asarray(class_gain_spec["class_log_gains"]),',
        '                            **raw_metadata(head_inputs.request, head_role, mode),\n'
        '                            class_log_gains=np.asarray(class_gain_spec["class_log_gains"]),')
    source = _replace(source, '                     class_gain_spec=class_gain_spec, **tags)',
        '                     class_gain_spec=class_gain_spec, **proof_metadata(head_inputs.request, head_role, mode), **tags)')
    source = _replace(source, '            class_gain_spec = validate_gain_spec(command.get("class_gain_spec"), cfg.n_choices, zero=command["mode"] == "anchor")',
        '            head_role = validate_role(command.get("head_role"), mode=command["mode"])\n'
        '            validate_command(head_inputs.request, head_role, command["mode"], command["parameters"], command.get("class_gain_spec"))\n'
        '            class_gain_spec = validate_gain_spec(command.get("class_gain_spec"), cfg.n_choices, zero=command["mode"] == "anchor")')
    source = _replace(source, '        self.plan = read(self.code / "paired_plan.json")\n',
        '        self.plan = read(self.code / "paired_plan.json")\n'
        '        self.head_inputs = load_inputs(self.code, load_capsule(self.job, self.code), self.job, self.geometry, self.protocol, self.plan)\n'
        '        self.head_role = "reference"\n')
    source = _replace(source, '                  class_gain_spec=zero_gain_spec(int(self.task[0])) if mode == "anchor" else self.class_gain_spec))',
        '                  head_role="technical-anchor" if mode == "anchor" else self.head_role,\n'
        '                  class_gain_spec=zero_gain_spec(int(self.task[0])) if mode == "anchor" else self.class_gain_spec))')
    compile(source, "shared_rank_one_native_worker.py", "exec")
    return source


def staged_overlay(source):
    source = _class_source(source, "staged")
    source = _replace(source, "from tools.filtered_wang_native import gain_identity",
        "from tools.filtered_wang_native import gain_identity\nfrom tools.shared_rank_one_wang_native import head_identity, validate_stage, proof_metadata")
    old = 'key = gain_identity(batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol), self.class_gain_spec, mode=mode)'
    source = _replace(source, old,
        'key = head_identity(gain_identity(batch_identity(mode, spec["items"], parameters, seed, spec["slots"], self.geometry, self.protocol), self.class_gain_spec, mode=mode), self.head_inputs.request, self.head_role, mode=mode)', 2)
    source = _replace(source, '        parameters = self._checked_parameters(parameters)',
        '        validate_stage(self.head_inputs.request, self.head_role, self.class_gain_spec, parameters, repeat_ids, phase, thresholds_hz)\n'
        '        parameters = self._checked_parameters(parameters)')
    source = _replace(source, '        physical_id = gain_identity(activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"]), self.class_gain_spec)',
        '        physical_id = head_identity(gain_identity(activity_identity(parameters, self.geometry, self.protocol, self.plan["phase_manifest_sha256"]), self.class_gain_spec), self.head_inputs.request, self.head_role)')
    source = _replace(source, 'trial_identity=gain_identity(trial_identity(parameters, self.geometry, protocol), self.class_gain_spec),',
        'trial_identity=head_identity(gain_identity(trial_identity(parameters, self.geometry, protocol), self.class_gain_spec), self.head_inputs.request, self.head_role),')
    source = _replace(source, 'class_gain_spec=self.class_gain_spec, readouts=readouts)',
        'class_gain_spec=self.class_gain_spec, **proof_metadata(self.head_inputs.request, self.head_role, "data"), readouts=readouts)')
    compile(source, "shared_rank_one_staged_runner.py", "exec")
    return source
