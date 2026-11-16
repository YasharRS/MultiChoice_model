from copy import deepcopy

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint, sha, write
from behavioral.research import t11_confidence_r10_gpu as worker


def rehash(plan):
    plan["plan_sha256"] = fingerprint({key: value for key, value in plan.items() if key != "plan_sha256"})


@pytest.fixture
def job(tmp_path, monkeypatch):
    anchor_path = tmp_path / "input_anchor.npz"
    np.savez_compressed(anchor_path, input_evidence=np.zeros((20, 30, 3)), gain_hz=worker.GAIN)
    anchor_sha = sha(anchor_path)
    monkeypatch.setattr(worker, "ANCHOR_SHA", anchor_sha)
    monkeypatch.setattr(worker, "CODE_ROOT", tmp_path)
    setting = dict(id="t11", mapping_sha256=worker.MAPPING, evidence_case="source_0", window_ms=1000.0,
                   gain=16.0, contrast=.25, circuit=worker.T11_CIRCUIT.to_dict())
    repeats = [4, 5, 6]
    batches = []
    for index in range(worker.N_BATCHES):
        repeat = repeats[(index - 1) // 27] if index else 0
        first = ((index - 1) % 27) * 20 if index else 80
        items = [dict(index=first + slot, repeat=repeat, expected_slot=slot, split="test_noisy") for slot in range(20)]
        batches.append(dict(index=index, setting=deepcopy(setting), items=items, technical_replay=index == 0,
                            phase=worker.DATA_PHASE if index else worker.REPLAY_PHASE,
                            native_seed=worker.SEEDS[repeat] if index else worker.OLD_SEED))
    plan = dict(stage=worker.STAGE, task=worker.TASK, native_execution=worker.BACKEND, seed=1729, batch_size=20,
                human_outcomes_included=False, raw_human_records_included=False, neural_seed=worker.OLD_SEED,
                coverage=dict(native_data_paths=1620, image_indices=list(range(540)), repeats=repeats), batches=batches)
    rehash(plan)
    return dict(native_plan=plan, tasks=[worker.TASK], n_choices=3, expected_checkpoint_sha256={worker.TASK: worker.CHECKPOINT},
                gain_hz=worker.GAIN, decision_readout=dict(worker.POLICY), native_execution=worker.BACKEND,
                native_seed=worker.OLD_SEED, new_native_image_paths=1620, required_GPU_workers=2,
                save_reserve_seconds=300, wall_seconds=5400, human_data_uploaded=False, human_fitting=False,
                snn_training=False, recurrent_fitting=False,
                baseline_anchor=dict(relative_path=anchor_path.name, sha256=anchor_sha, batch=5, version=1))


def save_capsule(job, folder, evidence):
    np.savez_compressed(folder / "evidence.npz", input_evidence=evidence)
    manifest = folder / "manifest.json"
    write(manifest, dict(schema=worker.SCHEMA, plan_sha256=job["native_plan"]["plan_sha256"],
                         checkpoint_sha256=worker.CHECKPOINT, mapping_sha256=worker.MAPPING,
                         gain_hz=worker.GAIN, file="evidence.npz", sha256=sha(folder / "evidence.npz")))
    job["evidence_capsule"] = dict(manifest_sha256=sha(manifest), relative_directory=folder.name)


def test_dispatch_binds_three_distinct_compilations_to_all_81_batches(job):
    plan = worker.validate_job(job)
    groups = worker.worker_batches(plan)
    assert [(group["gpu"], group["repeat"], group["seed"]) for group in groups] == [
        (0, 4, worker.SEEDS[4]), (1, 5, worker.SEEDS[5]), (0, 6, worker.SEEDS[6]),
    ]
    assert [index for group in groups for index in group["batches"]] == list(range(1, 82))


@pytest.mark.parametrize("corrupt, error", [
    ("duplicate", "An image occupied multiple slots"),
    ("swap", "Physical image slots changed"),
    ("same_seed", "Invalid phase, seed, or setting"),
    ("alter_circuit", "exact t11 connection and circuit"),
])
def test_valid_fingerprint_cannot_hide_misalignment(job, corrupt, error):
    plan = job["native_plan"]
    batches = plan["batches"]
    if corrupt == "duplicate":
        batches[1]["items"][0]["index"] = 1
    elif corrupt == "swap":
        batches[28]["items"][0]["index"], batches[28]["items"][1]["index"] = 1, 0
    elif corrupt == "same_seed":
        batches[28]["native_seed"] = batches[1]["native_seed"]
    else:
        for batch in batches:
            batch["setting"]["circuit"]["w_plus"] = 1.61
    rehash(plan)
    with pytest.raises(ValueError, match=error):
        worker.validate_job(job)


def test_capsule_keeps_ordinal_bins_in_exact_physical_envelope(job, tmp_path):
    evidence = np.zeros((82, 20, 30, 3))
    evidence[[1, 28, 55], 0, [0], 0] = 1.
    evidence[[1, 28, 55], 0, [29], 2] = 2.
    save_capsule(job, tmp_path, evidence)
    frozen = worker.Frozen(job, tmp_path)
    _, source, circuit, rates = frozen.batch_input(28)
    assert not source.flags.writeable
    assert circuit == worker.T11_CIRCUIT
    assert rates[500, 0, 0] == worker.GAIN
    assert rates[10499, 0, 2] == 2 * worker.GAIN
    assert not rates[:500].any()
    assert not rates[10500:].any()
    assert not rates[:, 1:, :].any()


def test_capsule_rejects_changed_stimulus_schedule_even_with_fresh_hashes(job, tmp_path):
    evidence = np.zeros((82, 20, 30, 3))
    evidence[28, 0, 0, 0] = 1.
    save_capsule(job, tmp_path, evidence)
    with pytest.raises(ValueError, match="changed between repeats"):
        worker.Frozen(job, tmp_path)
