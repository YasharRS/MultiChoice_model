"""Regression checks for the independently verified sized Wang release boundary."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bridge.schedule import construct_schedule
from decision.inputs import RateSchedule
from tools import review_sized_wang_hosted as review


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_terminal_status_without_complete_exact_publication_is_provisional(tmp_path):
    path = put(tmp_path/"terminal_receipt.json", dict(
        schema=review.observer.TERMINAL_SCHEMA, remote_terminal_status="RUNNING", artifacts_complete=False))
    with pytest.raises(ValueError, match="complete exact-version terminal backup"):
        review.exact_archive(path)


def test_low_cost_reference_requires_separate_margins_and_no_image_control():
    identity = {"center":{"test":1}}
    score = dict(J=.1, reference_acceptance_thresholds_met=True,
                 endpoints_within_pooled_human_margins={"choice":True,"accuracy":True,"DT":True,"confidence":True},
                 matched_reference_choice_guards={"accuracy":True},
                 joint_better_than={"no_image":True, "reference":False},
                 arms={})
    report = dict(selection={"kind":"verified_sized_center"}, optimizer_started=False, recommended="sized_center",
                  R1_waves=[], R3=[], R10_attempts=[], locked_R10_report=score, recommended_R10_report=score)
    archive = SimpleNamespace(verified={})
    assert review.verify_acceptance(archive, report, identity["center"], identity, {}, score, None) is score
    failed = dict(score, endpoints_within_pooled_human_margins=dict(score["endpoints_within_pooled_human_margins"], choice=False))
    with pytest.raises(ValueError, match="separate margins"):
        review.verify_acceptance(archive, report, identity["center"], identity, {}, failed, None)
    failed = dict(score, joint_better_than={"no_image":False, "reference":False})
    with pytest.raises(ValueError, match="no-image control"):
        review.verify_acceptance(archive, report, identity["center"], identity, {}, failed, None)


def test_published_report_cannot_export_only_a_cost_and_parameters(tmp_path):
    minimum = [review.RELEASE, review.FINAL, review.PARAMETERS, review.custody.CENTER, review.custody.IDENTITY]
    files = {name:put(tmp_path/f"record-{i}.json", {}) for i,name in enumerate(minimum)}
    archive = SimpleNamespace(verified=files)
    with pytest.raises(ValueError, match="report or plot inventory"):
        review.checked_release(archive, {}, {})
    files["wang_fit/center_refusal.json"] = put(tmp_path/"refusal.json", {})
    with pytest.raises(ValueError, match="pause or refusal"):
        review.checked_release(archive, {}, {})


@pytest.fixture
def sized_batch(tmp_path):
    task, seed = "3class", 7
    parameters = review.gpu.incumbent(task).to_dict()
    settings = dict(schema=review.gpu.GEOMETRY_SCHEMA, task=task, total_neurons=3000, center=parameters)
    geometry = dict(settings, geometry_sha256=review.gpu.digest(settings))
    job = dict(geometry=geometry, decision_readout=dict(rule="gated_sustained_same_winner", threshold_hz=20.,
                margin_hz=0., dwell_ms=50., gate_fraction=0.))
    cfg = review.gpu.native_config(task, seed, geometry)
    items = [dict(index=i, label=i % 3, noise_level=.92, source_id=f"s{i}", repeat=0, expected_slot=i)
             for i in range(cfg.batch_size)]
    evidence, gain = np.ones((20,30,3)), 8.
    clock = np.arange(30000)*cfg.dt_ms
    counts = np.zeros((20,3,30000),dtype=np.uint16)
    for slot in range(20):
        counts[slot,slot % 3,500:2000] = 3
    chosen = review.apply_policy(review.causal_rates(counts,dt_ms=cfg.dt_ms,pool_size=cfg.pool_size),
                                 clock, job["decision_readout"],window_ms=1000.)
    tags = review.gpu.geometry_tags(geometry)
    rows = [dict(review.gpu.endpoint(item,chosen,slot,seed), **tags) for slot,item in enumerate(items)]
    assert all(row["choice"] == row["label"] for row in rows)
    folder = f"wang_fit/native/trials/{review.gpu.trial_identity(parameters,geometry)}/repeat-00/batch-0000"
    attempt = "attempt-" + "1"*32 + "/"
    archive = SimpleNamespace(verified={}, files={})

    def register(name):
        local = tmp_path/name.rsplit("/",1)[-1]
        token = sha256(local.read_bytes()).hexdigest()
        archive.verified[name] = local
        archive.files[name] = dict(sha256=token, downloaded_bytes=local.stat().st_size)
        return token

    def write_archive(name, value):
        path = tmp_path / name
        np.savez_compressed(path,**value)
        return register(f"{folder}/{attempt}{name}")

    variables = review.expected_variables(cfg, parameters)
    packed = RateSchedule(construct_schedule(evidence, gain, offset_ms=1050.)).packed(cfg)
    material = dict(variables, **{"wang_stimulus_rates.values":packed})
    specs = [dict(kind="VariableView" if name in variables else "TimedArray", variable=name, filename="sha",
                 shape=list(value.shape), dtype=str(value.dtype), bytes=value.nbytes,
                 sha256=sha256(value.tobytes()).hexdigest(), exact_official_serialized_bytes=True)
             for name,value in material.items()]
    arguments = "runtime_arguments.json"
    readback = "runtime_arguments.readback.npz"
    returned = write_archive(readback, variables)
    put(tmp_path/arguments,dict(status="device_run_completed_readback_verified", arrays=specs,
         parameter_readback=[dict(variable=k, passed=True, elements=v.size) for k,v in variables.items()],
         readback_payload=dict(file_name=readback, sha256=returned, bytes=(tmp_path/readback).stat().st_size)))
    arg = register(f"{folder}/{attempt}{arguments}")

    def activity(count_values, policy_values):
        raw = write_archive("activity.npz",dict(pool_counts=count_values,time_ms=clock,
                            input_evidence=evidence,gain_hz=gain,**policy_values))
        put(tmp_path/"verified.json",dict(key=review.gpu.batch_identity("data",items,parameters,seed,list(range(20)),geometry),
            activity=attempt+"activity.npz",activity_sha256=raw,argument_receipt_sha256=arg,
            native_start=1.0,native_end=2.0,rows=rows,**tags))
        register(f"{folder}/verified.json")

    activity(counts, chosen)
    arguments = (archive,folder,"data",items,parameters,cfg,job,evidence,gain)
    return arguments, rows, counts, chosen, activity


def test_native_uint16_batch_replays_real_sized_pool_rates_and_parameters(sized_batch):
    arguments, rows, *_ = sized_batch
    raw, recreated = review.audit_batch(*arguments)
    assert recreated == rows and raw["total_neurons"] == 3000
    assert all(row["geometry_sha256"] == raw["geometry_sha256"] for row in rows)


def test_resealed_legacy_uint8_and_false_reported_choice_fail(sized_batch):
    arguments, _, counts, chosen, write_activity = sized_batch
    write_activity(counts.astype(np.uint8), chosen)
    with pytest.raises(ValueError, match="legacy uint8"):
        review.audit_batch(*arguments)
    altered = dict(chosen, choice=(chosen["choice"]+1) % 3)
    write_activity(counts, altered)
    with pytest.raises(ValueError, match="do not replay"):
        review.audit_batch(*arguments)



def test_both_approved_cuda_workers_need_exact_commands_and_results(tmp_path):
    root = "wang_fit/native/sessions/published-session/123"
    params = {"sample": .25}
    specs = [[{"batch":"first"}], [{"batch":"second"}]]
    proofs = [[{"activity":"first"}], [{"activity":"second"}]]
    published = {}
    for gpu in range(2):
        folder = root + f"/gpu{gpu}/"
        name = "command-00001.json"
        published[folder+name] = put(tmp_path/f"command{gpu}.json", dict(mode="data", parameters=params, batches=specs[gpu]))
        published[folder+"result-00001.json"] = put(tmp_path/f"result{gpu}.json", dict(ok=True, records=proofs[gpu]))
    archive = SimpleNamespace(verified=published)
    assert review.assigned_pair(archive, [root], params, specs, proofs, mode="data")
    del published[root+"/gpu1/result-00001.json"]
    assert not review.assigned_pair(archive, [root], params, specs, proofs, mode="data")
