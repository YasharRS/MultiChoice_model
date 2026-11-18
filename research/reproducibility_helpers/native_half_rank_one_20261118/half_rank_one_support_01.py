"""Exact half-amplitude input/bootstrap adapters; original physics stays frozen."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import inspect
import json
import os
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
REPO = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
APPROVED = REPO.with_name("Multichoice_goal38_approved_c119e37")
OUT = BASE / "output/filtered_wang_fit_20261118_01"
IND = OUT.with_name(OUT.name + "_independent")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
from threadpoolctl import threadpool_limits
from tools import review_shared_rank_one_wang_native as core
from tools import export_shared_K3_connector_native_input as exported

AMPLITUDE = .5
FULL_MANIFEST = OUT / "shared_K3_connector_native_input_01/export_manifest.json"
FULL_MANIFEST_SHA = "bbcf9f7f23d7cc8d436083ee84f0b2d7e5dac2bdcabff16853bccb7389643efa"
FROZEN_DIRECTION_SHA = "6d9e5d090ebfe7e3b54f267357a17535e728e35a4f0d6a19c4fceb838d73c33b"
FULL_BANK = OUT / "shared_K3_rank_one_terminal_ERROR_collector_01/verified_bank.json"
FULL_BANK_SHA = "bef8c94e3d2d1cce67699cf3e116bd3fcbcd351ee1c93dba35e7921a3e034640"
SCIENCE_REVIEW = IND / "actual_shared_K3_rank_one_R1_review_01.json"
SCIENCE_REVIEW_SHA = "698d0495eb8c53cdc1b2bb3ccf7ff373ff453bf7e5b87398faefd51c664f4eaf"
LOCALIZATION_SHA = "d2cff7cefb912f9ca2ce19633c0cadd4107dc8a8c0b5e6edf2d2d49fc3954524"
SOURCE_SHA = {
    "tools/review_shared_rank_one_wang_native.py": "f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c",
    "tools/export_shared_K3_connector_native_input.py": "346c12b0ccd496155723857a52bf04442fcd951e77780f399545cef41cad48c4",
    "tools/prepare_shared_rank_one_wang.py": "267183d9903ce1e7d8b17eb6671c18f367b6a75b894817e364ce3d4f9bccd9fb",
    "tools/collect_shared_rank_one_wang.py": "e8344fe63b55cea55d8ccfba938aa08f18299260a4c95b5fc530b5589fc12404",
    "tools/shared_rank_one_wang_native.py": "42ac1a9cf80d77ffce05f0b5e9c612096e2581251570c657d673ff0018e9855d",
    "tools/shared_rank_one_wang_hosted_entry.py": "e8c826435247d803a971dfa2b4c703c4e7b13ada439c54d42aab931a24d75b87",
}
ORIGINAL_LOAD_EXPORT = core.load_export
ORIGINAL_CHECK_ARRAYS = core.check_arrays
require, read, pin, checked, encoded, digest = (getattr(core, name) for name in ("require", "read", "pin", "checked", "encoded", "digest"))


def exact_pin(path, expected):
    receipt = pin(path)
    require(receipt["sha256"] == expected, "Pinned scientific/source evidence changed: " + Path(path).name)
    return receipt


def verify_sources():
    return {name: exact_pin(REPO / name, value) for name, value in SOURCE_SHA.items()}


def localization_pin():
    matches = [path for path in IND.glob("*localization*01.json") if pin(path)["sha256"] == LOCALIZATION_SHA]
    require(len(matches) == 1, "One exact independently reviewed R1 localization required")
    return pin(matches[0])


def half_spec():
    return dict(schema="fixed_shared_K3_rank_one_half_amplitude_v1", amplitude=AMPLITUDE,
        formula="W_half = W0 + 0.5 * a * b.T BEFORE ReLU and frozen contrast",
        frozen_direction=FROZEN_DIRECTION_SHA, fixed_b=[0., 1., -1.],
        original_full_input=exact_pin(FULL_MANIFEST, FULL_MANIFEST_SHA),
        original_actual_R1_bank=exact_pin(FULL_BANK, FULL_BANK_SHA),
        independent_actual_R1_review=exact_pin(SCIENCE_REVIEW, SCIENCE_REVIEW_SHA),
        independent_changed_image_localization=localization_pin(),
        new_fits=0, new_directions=0, amplitude_search=False, accepted=False)


def validate_half_manifest(manifest):
    require(manifest.get("half_amplitude_experiment") == half_spec(),
            "Only the single registered half-amplitude of the original frozen direction is eligible")
    require(manifest.get("derived_by") == pin(__file__), "Half input reconstruction source changed")
    require(manifest["identity"]["direction"] == FROZEN_DIRECTION_SHA
            and manifest["pins"]["direction"]["sha256"] == FROZEN_DIRECTION_SHA
            and manifest["identity"]["class_gain_spec"]["class_log_gains"] == [0., .05, -.05]
            and manifest["identity"]["intrinsic_parameters"] == read(FULL_MANIFEST)["identity"]["intrinsic_parameters"],
            "Frozen direction, single class scaling or Wang theta0 changed")


def check_half_arrays(manifest, direction, phi, base_head, head, candidate, technical):
    validate_half_manifest(manifest)
    require(direction == read(checked(read(FULL_MANIFEST)["pins"]["direction"])), "Frozen a/b direction changed")
    a = np.asarray(direction["a"], dtype=np.float64)
    b = np.asarray(direction["b"], dtype=np.float64)
    require(np.array_equal(head, base_head + AMPLITUDE * a[:, None] * b), "Head is not exactly W0 + .5 a b.T")
    require(np.array_equal(head[:, 0], base_head[:, 0]), "The fixed zero Cow contrast changed")
    effective = deepcopy(direction)
    effective["a"] = (AMPLITUDE * a).tolist()
    result = ORIGINAL_CHECK_ARRAYS(manifest, effective, phi, base_head, head, candidate, technical)
    delta = phi @ head - phi @ base_head
    bound = direction["bound"]
    require(np.max(np.abs(delta[:, :6])) <= AMPLITUDE * bound["early_action_limit"] * (1 + 1e-9)
            and np.max(np.abs(delta)) <= AMPLITUDE * bound["whole_schedule_action_limit"] * (1 + 1e-9),
            "Half-amplitude early/full action bound exceeded")
    return result


def load_half_export(path):
    verify_sources()
    validate_half_manifest(read(path))
    original = core.check_arrays
    core.check_arrays = check_half_arrays
    try:
        return ORIGINAL_LOAD_EXPORT(path)
    finally:
        core.check_arrays = original


def write_json_new(path, value):
    return exported.save_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode() + b"\n")


def export_half(output):
    """Deterministic scalar shrinkage only, with no fitting or target reads."""
    verify_sources()
    spec = half_spec()
    output = Path(output)
    require(not output.exists(), "Preserve all previous input exports")
    # Reuse the original independently reviewed full export, including its
    # exact reconstruction, original capsule bytes and row/seed schedule audit.
    full = ORIGINAL_LOAD_EXPORT(checked(spec["original_full_input"]))
    manifest = deepcopy(full["manifest"])
    direction = read(checked(manifest["pins"]["direction"]))
    phi = np.load(checked(direction["feature_array"]), mmap_mode="r", allow_pickle=False)
    w0 = np.load(checked(direction["base_head"]), allow_pickle=False)
    a, b = (np.asarray(direction[name], dtype=np.float64) for name in ("a", "b"))
    with threadpool_limits(limits=1):
        head = w0 + AMPLITUDE * a[:, None] * b
        evidence = exported.evidence_from_head(phi, head, .25)
        # Shrinking the weights must precede ReLU; averaging already rectified
        # endpoint tensors is not this experiment.
        require(np.array_equal(exported.evidence_from_head(phi, w0, .25), full["original_evidence"]),
                "The fixed original sensory tensor changed")
        domain = exported.scheduled_domain(evidence, full["gain_hz"], full["identity"]["native_protocol"], [0., .05, -.05])
    head_bytes, evidence_bytes = BytesIO(), BytesIO()
    np.save(head_bytes, head, allow_pickle=False)
    np.save(evidence_bytes, evidence, allow_pickle=False)
    technical = checked(manifest["payloads"]["original_technical_evidence"]).read_bytes()
    output.mkdir(parents=True)
    payloads = dict(original_technical_evidence=exported.save_bytes(output / "original_technical_evidence.npz", technical),
        candidate_DATA_evidence=exported.save_bytes(output / "candidate_DATA_evidence.npy", evidence_bytes.getvalue()),
        candidate_shared_head=exported.save_bytes(output / "candidate_shared_head.npy", head_bytes.getvalue()))
    identity = deepcopy(full["identity"])
    identity.update(candidate_head=payloads["candidate_shared_head"]["sha256"], candidate_evidence=payloads["candidate_DATA_evidence"]["sha256"],
        candidate_evidence_canonical_float64_C_order_sha256=digest(evidence.tobytes(order="C")),
        candidate_head_canonical_float64_C_order_sha256=digest(head.tobytes(order="C")))
    manifest.update(recorded_at=datetime.now(timezone.utc).isoformat(), identity=identity,
        input_identity_sha256=digest(encoded(identity)), payloads=payloads, full_schedule_domain=domain,
        half_amplitude_experiment=spec, derived_by=pin(__file__), new_fits=0)
    # Verify using the same native input audit plus the explicit .5 formula.
    with threadpool_limits(limits=1):
        check_half_arrays(manifest, direction, phi, w0, head, evidence, technical)
    receipt = write_json_new(output / "export_manifest.json", manifest)
    loaded = load_half_export(checked(receipt))
    require(loaded["identity"] == identity, "Half input readback changed")
    return receipt


def safe_display(source):
    before = '"recommended": report["recommended"]'
    after = '"recommended": report.get("recommended")'
    require(source.count(before) == 1 and after not in source, "Exact optional report-display boundary changed")
    result = source.replace(before, after, 1)
    require(result.replace(after, before, 1) == source, "Notebook changed beyond the optional display field")
    return result


def original_notebook_source(deploy, payload, overlays, task, geometry):
    exact_pin(APPROVED / "tools/review_wang_accuracy_dt_native.py", "2a80f11558a87ae59e74517a69a91a6f9b795b7e716d55a9ff02452d46e624a5")
    require(Path(deploy.__file__).resolve() == APPROVED / "tools/deploy_wang_accuracy_dt.py", "Approved notebook constructor required")
    source = inspect.getsource(deploy.notebook)
    marker = '    with path.open("x", encoding="utf-8") as out:'
    require(source.count(marker) == 1, "Approved notebook constructor boundary changed")
    source = source[:source.index(marker)] + "    return package, source\n"
    namespace = dict(deploy.__dict__)
    exec(compile(source, str(Path(__file__).resolve()) + ":RAM_notebook_source", "exec"), namespace)
    return namespace["notebook"](Path("RAM_ONLY_NEVER_WRITTEN.ipynb"), payload, overlays, task, geometry)


def half_notebook(deploy, path, payload, overlays, task, geometry):
    package, original = original_notebook_source(deploy, payload, overlays, task, geometry)
    source = safe_display(original)
    compile(source, str(path), "exec")
    book = deploy.nbformat.v4.new_notebook(
        cells=[deploy.nbformat.v4.new_markdown_cell("# Three alternatives · fixed half-amplitude native Wang comparison"),
               deploy.nbformat.v4.new_code_cell(source)],
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    deploy.nbformat.validate(book)
    with Path(path).open("x", encoding="utf-8") as stream:
        deploy.nbformat.write(book, stream)
    return package, deploy.bind(path)


def verify_half_bootstrap(deploy, sealed, uploaded, inputs):
    package, original = original_notebook_source(deploy, inputs["manifest"]["pins"]["original_capsule"],
                                                uploaded, "3class", inputs["identity"]["geometry"])
    book = read(checked(sealed["notebook"]))
    cells = [cell["source"] for cell in book["cells"] if cell["cell_type"] == "code"]
    require(len(cells) == 1 and "".join(cells[0]) == safe_display(original) and package == sealed["package_sha256"],
            "Half notebook differs outside its exact approved overlay and optional summary display")


@contextmanager
def half_collector_scope(collector):
    """Adapt only local half-head reconstruction and safe notebook display."""
    verify_sources()
    original_load, original_bootstrap = core.load_export, collector.verify_bootstrap
    core.load_export, collector.verify_bootstrap = load_half_export, verify_half_bootstrap
    try:
        yield
    finally:
        core.load_export, collector.verify_bootstrap = original_load, original_bootstrap
