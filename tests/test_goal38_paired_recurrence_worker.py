"""Regression checks for the archived physical input and paired native accounting."""

from copy import deepcopy

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint, sha, write
from behavioral.research.paired_recurrence_bank import (
    ARCHIVED_GAIN_HZ, BACKEND, CIRCUIT_VARIANT, DATA_PHASE, GAIN, SCHEMA, SEED, STAGE,
    FrozenBatches, dispatch, validate_job,
)
from decision.config import WangConfig
from decision.recurrence_ablation import RecurrenceCircuit
from tools.goal38_paired_recurrence_worker_source import MODULE, render


def make_job(task):
    item = dict(index=13, repeat=1, expected_slot=0, split="test_noisy")
    setting = dict(
        id="reference", evidence_case="causal-kernel", mapping_sha256="a" * 64,
        gain=GAIN[task], contrast=1.0, window_ms=1000.0,
        circuit=RecurrenceCircuit().to_dict(),
    )
    disabled = dict(setting, id="off", circuit=RecurrenceCircuit(
        recurrent_E_switch=0.0, recurrent_I_switch=0.0,
    ).to_dict())
    batches = [
        dict(index=0, phase="baseline_anchor", setting=setting, items=[item] + [None] * 19),
        dict(index=1, phase=DATA_PHASE, setting=disabled, items=[item] + [None] * 19),
    ]
    plan = dict(
        schema="human_pilot_native_plan_v1", task=task, repeat=1, stage=STAGE,
        native_execution=BACKEND, seed=1729, neural_seed=SEED, batch_size=20,
        human_outcomes_included=False, raw_human_records_included=False,
        batches=batches, coverage=dict(image_indices=[13], native_data_paths=1),
    )
    plan["plan_sha256"] = fingerprint(plan)
    return dict(
        tasks=[task], n_choices=int(task[0]), native_seed=SEED, native_execution=BACKEND,
        required_GPU_workers=2, circuit_variant=CIRCUIT_VARIANT, stimulus_envelope_ms=1050.0,
        gain_hz=ARCHIVED_GAIN_HZ[task], recurrent_fitting=False, snn_training=False,
        human_fitting=False, human_data_uploaded=False, native_plan=plan,
        expected_checkpoint_sha256={task: "b" * 64}, evidence_capsule={},
    )


def write_capsule(source, job, data):
    task = job["tasks"][0]
    file = source / "repeat_1.npz"
    np.savez(file, input_evidence=data)
    manifest = dict(
        schema=SCHEMA, task=task, checkpoint_sha256=job["expected_checkpoint_sha256"][task],
        mapping_sha256="a" * 64, gain_hz=job["gain_hz"],
        shards={"1": dict(file=file.name, sha256=sha(file), plan_sha256=job["native_plan"]["plan_sha256"])},
    )
    path = source / "manifest.json"
    write(path, manifest)
    job["evidence_capsule"]["manifest_sha256"] = sha(path)


@pytest.mark.parametrize("task", ["3class", "4class"])
def test_archived_hz_scale_and_clock_are_preserved(tmp_path, task):
    job = make_job(task)
    evidence = np.zeros((2, 20, 30, job["n_choices"]), dtype=np.float64)
    evidence[:, 0, 0, 0] = 0.25
    evidence[:, 0, -1, 0] = 0.125
    write_capsule(tmp_path, job, evidence)
    capsule = FrozenBatches(tmp_path, job)
    cfg = WangConfig(job["n_choices"], batch_size=20, seed=SEED, stim_on_ms=50, stim_off_ms=1050)
    for batch in job["native_plan"]["batches"]:
        events, gain, valid, circuit, schedule, _ = capsule.batch_input(batch, cfg)
        assert gain == ARCHIVED_GAIN_HZ[task]
        assert valid == [0] and np.array_equal(events, evidence[batch["index"]])
        assert circuit.recurrent_E_switch == circuit.recurrent_I_switch == (1 - batch["index"])
        assert schedule[500, 0, 0] == 0.25 * gain
        assert schedule[10499, 0, 0] == 0.125 * gain
        assert not schedule[:500].any() and not schedule[10500:].any()
        assert not schedule[:, 1:].any()

    wrong_gain = dict(job, gain_hz=GAIN[task])
    with pytest.raises(ValueError, match="fixed native comparison"):
        validate_job(wrong_gain)
    evidence[1, 8, 0, 0] = 0.1
    write_capsule(tmp_path, job, evidence)
    with pytest.raises(ValueError, match="padded replica"):
        FrozenBatches(tmp_path, job)


def test_one_shard_cannot_count_replay_or_another_repeat_as_data():
    plan = make_job("3class")["native_plan"]
    assert dispatch(plan)["batches_by_gpu"] == {"0": [0], "1": [1]}
    assert dispatch(plan)["replay_batch_index"] == 0
    changed = deepcopy(plan)
    changed["batches"][1]["items"][0]["repeat"] = 2
    changed["plan_sha256"] = fingerprint({k: v for k, v in changed.items() if k != "plan_sha256"})
    with pytest.raises(ValueError, match="Foreign or repeated data path"):
        dispatch(changed)


def test_derived_worker_uses_the_existing_physical_helpers():
    worker = {"__name__": "paired_test"}
    exec(compile(render(), MODULE, "exec"), worker)
    from behavioral.research.recurrence_image_gpu import physical_device, verify_old_anchor

    assert worker["physical_device"] is physical_device
    assert worker["verify_old_anchor"] is verify_old_anchor
    plan = make_job("4class")["native_plan"]
    rows = [
        dict(gpu=0, assigned_batches=[0], status="complete", batches=[
            dict(index=0, n=1, phase="baseline_anchor", candidate="reference"),
        ]),
        dict(gpu=1, assigned_batches=[1], status="complete", batches=[
            dict(index=1, n=1, phase=DATA_PHASE, candidate="off"),
        ]),
    ]
    assert [row["gpu"] for row in worker["merge_worker_results"](plan, rows, complete=True)] == [0, 1]
    rows[1]["batches"] = []
    with pytest.raises(ValueError, match="All canonical batches"):
        worker["merge_worker_results"](plan, rows, complete=True)

