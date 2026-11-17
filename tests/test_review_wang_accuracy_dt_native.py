"""The 500 ms review must bind the actual drive and both physical GPU outputs."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from behavioral.research.roshan_native_protocol import make_protocol, stimulus_schedule
from decision.inputs import RateSchedule
from tools import review_wang_accuracy_dt_native as stage
from tools import review_sized_wang_hosted as sized


def test_bare_parent_alias_must_resolve_to_the_completed_private_requested_version(monkeypatch):
    from tools import deploy_sized_wang_hosted_resume as hosted
    from tools import deploy_wang_accuracy_dt as deployment

    ref = "owner/sealed-parent"
    metadata = SimpleNamespace(ref=ref, id=21, is_private=True, current_version_number=1)
    source = '{"cells":[]}'
    fingerprint = deployment.kaggle.notebook_fingerprint(source)
    monkeypatch.setattr(deployment.kaggle, "get_existing",
                        lambda *_: SimpleNamespace(metadata=metadata, blob=SimpleNamespace(source=source)))
    monkeypatch.setattr(hosted, "exact_kernel", lambda *_: (metadata, fingerprint))
    monkeypatch.setattr(deployment.kaggle, "status_request", lambda *_: {
        "status": "COMPLETE", "checked_at": "2026-11-17T12:00:00+00:00"})
    args = object(), {"account": "owner"}, [{"ref": ref, "version": 1}]
    proof = deployment.attest_parent_sources(*args, [ref])
    assert proof[0]["resolution"] == "current_exact_private_complete"
    assert proof[0]["source_fingerprint"] == fingerprint
    metadata.current_version_number = 2
    with pytest.raises(ValueError, match="does not resolve"):
        deployment.attest_parent_sources(*args, [ref])


def test_restored_cache_receipt_and_archived_bytes_match_the_uploaded_manifest(tmp_path):
    from tools.wang_staged_cache import SCHEMA

    ref = dict(ref="owner/sealed-parent", version=1)
    item = dict(name="native/trials/circuit/activity.npz", sha256="a" * 64, bytes=72)
    manifest = dict(schema=SCHEMA, parents=[dict(ref, files=[item])])
    overlay = {"import_native_cache.json": json.dumps(manifest).encode()}
    receipt = tmp_path / "restored_native_cache.json"
    receipt.write_text(json.dumps({"parents": [dict(ref, files=1)]}), encoding="utf-8")
    key = "wang_fit/" + item["name"]
    archive = SimpleNamespace(verified={"wang_fit/restored_native_cache.json": receipt},
                              files={key: {"sha256": item["sha256"], "downloaded_bytes": 72}})
    stage.verify_restored_cache(archive, dict(parents=[ref]), overlay)
    archive.files[key]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="bytes differ"):
        stage.verify_restored_cache(archive, dict(parents=[ref]), overlay)


def test_exact_short_drive_and_decoding_replay(tmp_path):
    parameters = sized.gpu.incumbent("3class").to_dict()
    settings = dict(schema=sized.gpu.GEOMETRY_SCHEMA, task="3class", total_neurons=3000, center=parameters)
    geometry = dict(settings, geometry_sha256=sized.gpu.digest(settings))
    protocol = make_protocol()
    job = dict(geometry=geometry, native_protocol=protocol)
    cfg = sized.gpu.native_config("3class", 7, geometry, protocol)
    evidence = np.full((20, 30, 3), 0.25)
    gain = 8.
    raw = np.zeros((20, 3, 30000), dtype=np.uint16)
    raw[:, 0, 500:2000] = 3
    clock = np.arange(30000) * cfg.dt_ms
    raw_view = dict(pool_counts=raw, time_ms=clock)
    alternative = make_protocol(threshold_hz=30)
    choices = stage.decode_thresholds(raw_view, cfg, {25.:protocol, 30.:alternative})
    chosen = choices[25.]
    assert np.all(choices[30.]["crossing_time_ms"] > chosen["crossing_time_ms"])
    items = [dict(index=slot, label=0, source_id=f"f{slot}", noise_level=.92, repeat=0, expected_slot=slot)
             for slot in range(20)]
    tags = sized.gpu.native_tags(geometry, protocol)
    rows = [dict(sized.gpu.endpoint(item, chosen, slot, cfg.seed), **tags) for slot, item in enumerate(items)]
    archive = SimpleNamespace(verified={}, files={})
    folder, attempt = "batch-0000", "attempt-" + "1" * 32
    prefix = folder + "/" + attempt

    def register(name, data):
        path = tmp_path / name.split("/")[-1]
        if isinstance(data, dict):
            path.write_text(json.dumps(data), encoding="utf-8")
        archive.verified[name] = path
        archive.files[name] = dict(sha256=sha256(path.read_bytes()).hexdigest(), downloaded_bytes=path.stat().st_size)
        return archive.files[name]["sha256"]

    activity = "activity.npz"
    np.savez_compressed(tmp_path / activity, **raw_view, input_evidence=evidence, gain_hz=gain, **chosen)
    activity_sha = register(f"{prefix}/{activity}", None)
    variables = sized.expected_variables(cfg, parameters)
    readback = "runtime_arguments.readback.npz"
    np.savez_compressed(tmp_path / readback, **variables)
    rb_sha = register(f"{prefix}/{readback}", None)
    timed = "wang_stimulus_rates.values"
    schedule = RateSchedule(stimulus_schedule(evidence, gain, cfg, protocol)).packed(cfg)
    arrays = [dict(kind="VariableView" if name in variables else "TimedArray", variable=name, filename="sha",
                   shape=list(val.shape), dtype=str(val.dtype), bytes=val.nbytes,
                   sha256=sha256(val.tobytes()).hexdigest(), exact_official_serialized_bytes=True)
              for name, val in dict(variables, **{timed:schedule}).items()]
    receipt = dict(status="device_run_completed_readback_verified", arrays=arrays,
                   parameter_readback=[dict(variable=name, passed=True, elements=val.size) for name, val in variables.items()],
                   readback_payload=dict(file_name=readback, sha256=rb_sha, bytes=(tmp_path / readback).stat().st_size))
    receipt_name = f"{prefix}/runtime_arguments.json"
    proof = dict(key=sized.gpu.batch_identity("data", items, parameters, cfg.seed, list(range(20)), geometry, protocol),
                 activity=f"{attempt}/{activity}", activity_sha256=activity_sha,
                 native_start=1.0, native_end=2.0, rows=rows, **tags)

    def review():
        proof["argument_receipt_sha256"] = register(receipt_name, receipt)
        register(f"{folder}/verified.json", proof)
        return sized.audit_batch(archive, folder, "data", items, parameters, cfg, job, evidence, gain)

    assert review()[1] == rows
    arrays[-1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Applied array differs"):
        review()


def test_only_registered_preferred_controls_change_their_physical_dose():
    from behavioral.research import roshan_native_protocol as protocol

    legacy = make_protocol()
    registered = make_protocol(positive_control="preferred_240_hz_rivals_40_hz")
    assert protocol.positive_control_name(legacy) == "40 Hz"
    assert protocol.positive_control_name(registered) == "240/40 Hz"
    assert protocol.at_threshold(registered, 30.)["positive_control"] == registered["positive_control"]
    for k in (3, 4):
        gain = 8.
        target = k - 1
        preferred = dict(control="preferred", preferred=target)
        equal = dict(control="equal")
        blank = dict(control="background")
        original = sized.expected_control_evidence(preferred, k, gain, legacy)
        assert np.allclose(original[:, target] * gain, 50.24)
        rates = sized.expected_control_evidence(preferred, k, gain, registered) * gain
        assert np.array_equal(rates[:, target], np.full(30, 240.))
        assert np.array_equal(rates[:, :target], np.full((30, target), 40.))
        assert np.all(sized.expected_control_evidence(equal, k, gain, registered) * gain == 40.)
        assert np.all(sized.expected_control_evidence(blank, k, gain, registered) == 0.)
        goal = [dict(control="preferred", preferred=label) for label in range(k)]
        gates = stage.native_gates(goal, {"choice": np.arange(k)}, k, registered)
        assert gates["preferred"]["eligible"]
        assert "240/40 Hz" in gates["preferred"]["interpretation"]


def test_promoted_suffix_binds_each_device_command(tmp_path):
    files, root = {}, "wang_fit/native/sessions/session/7"
    parameters = {"probe": 1}
    specs = [dict(path=f"/kaggle/working/stage/{n}") for n in range(4)]
    proofs = [dict(identity=n) for n in range(4)]

    def save(name, data):
        path = tmp_path / f"record-{len(files)}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        files[name] = path

    for number, (spec, proof) in enumerate(zip(specs, proofs, strict=True)):
        worker = f"{root}/gpu{number % 2}/"
        save(f"{worker}command-{number}.json", dict(mode="data", parameters=parameters, batches=[spec]))
        save(f"{worker}result-{number}.json", dict(ok=True, records=[proof]))
    archive = SimpleNamespace(verified=files)
    assert stage.assigned_batches(archive, [root], parameters, specs, proofs, mode="data")
    del files[f"{root}/gpu1/result-3.json"]
    assert not stage.assigned_batches(archive, [root], parameters, specs, proofs, mode="data")
