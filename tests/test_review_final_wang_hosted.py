from copy import deepcopy
import hashlib
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from behavioral.pilot.common import sha, write
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.final_wang_native import incumbent
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from tools.final_wang_kaggle_gpu import digest, endpoint
from tools.final_wang_kaggle_loop import SCHEMA
from tools import review_final_wang_hosted as review
from tools.review_final_wang_hosted import audit_assignment, audit_batch, audit_selection, compare_score


def test_hosted_audit_replays_counts_and_rejects_tampered_evidence_and_score(tmp_path):
    batch = tmp_path / "batch-0000"
    attempt = batch / "attempt-fixture"
    attempt.mkdir(parents=True)
    activity = attempt / "activity.npz"
    receipt = attempt / "runtime_arguments.json"
    readback = attempt / "runtime_arguments.readback.npz"

    policy = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                  dwell_ms=50., gate_fraction=0.)
    job = dict(n_choices=3, decision_readout=policy)
    seed = 2026110201
    parameters = incumbent("3class").to_dict()
    items = [dict(index=i, repeat=0, label=i % 3, noise_level=0.1, source_id=f"stimulus-{i}")
             for i in range(20)]
    capsule = SimpleNamespace(
        evidence=np.arange(20 * 30 * 3, dtype=np.float64).reshape(20, 30, 3) / 1800.,
        gain=10.,
    )
    counts = np.zeros((20, 3, 30000), dtype=np.uint8)
    for item in items:
        counts[item["index"], item["label"], 500:3000] = 1
    times = np.arange(30000, dtype=np.float64) * 0.1
    chosen = apply_policy(causal_rates(counts), times, policy, window_ms=1000.)
    assert chosen["choice"].tolist() == [item["label"] for item in items]
    rows = [endpoint(item, chosen, slot, seed) for slot, item in enumerate(items)]

    gaba = np.array([parameters["gaba_decay_ms"] * 0.001])
    np.savez_compressed(readback, fit_tau_gaba=gaba)
    schedule = RateSchedule(construct_schedule(capsule.evidence, capsule.gain, offset_ms=1050.)).packed(
        WangConfig(3, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.))

    def spec(name, kind, array):
        raw = array.tobytes(order="C")
        return dict(variable=name, kind=kind, shape=list(array.shape), dtype=str(array.dtype),
                    filename=name + ".bin", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    exact_official_serialized_bytes=True)

    write(receipt, dict(
        status="device_run_completed_readback_verified",
        arrays=[spec("fit_tau_gaba", "VariableView", gaba),
                spec("wang_stimulus_rates.values", "TimedArray", schedule)],
        parameter_readback=[dict(variable="fit_tau_gaba", passed=True, elements=1)],
        readback_payload=dict(file_name=readback.name, sha256=sha(readback)),
    ))
    proof = dict(
        key=digest(dict(mode="data", values=items, parameters=parameters, seed=seed, slots=list(range(20)))),
        activity=activity.relative_to(batch).as_posix(),
        argument_receipt_sha256=sha(receipt), native_start=1., native_end=3., rows=rows,
    )

    def publish(evidence, *, update_hash):
        np.savez_compressed(activity, pool_counts=counts, time_ms=times, input_evidence=evidence,
                            gain_hz=capsule.gain, **chosen)
        if update_hash:
            write(batch / "verified.json", dict(proof, activity_sha256=sha(activity)))

    publish(capsule.evidence, update_hash=True)
    assert audit_batch(batch, "data", items, seed, parameters, capsule, job) == rows

    modified = capsule.evidence.copy()
    modified[0, 0, 0] += 1.
    publish(modified, update_hash=False)
    with pytest.raises(ValueError, match="CUDA batch artifact changed"):
        audit_batch(batch, "data", items, seed, parameters, capsule, job)
    publish(modified, update_hash=True)
    with pytest.raises(ValueError, match="Frozen sensory schedule changed"):
        audit_batch(batch, "data", items, seed, parameters, capsule, job)

    replayed = dict(
        task="3class", parameters=parameters, repeat_ids=[0], status="scored",
        complete_coverage=True, actual_native_objective=True, native_controls_eligible=True,
        matched_reference_choice_guards={"accuracy": True},
        endpoints_within_pooled_human_margins={"accuracy": True},
        joint_better_than={"reference": True, "no_image": True},
        J=0.5, reference_J=0.55, no_image_J=0.8,
        arms={"candidate": {"metrics": {"accuracy_mae": 0.01}}},
    )
    produced = deepcopy(replayed)
    produced["J"] += 5e-13
    compare_score(produced, replayed)
    produced["J"] += 1e-7
    with pytest.raises(ValueError, match="Independent cost check failed for J"):
        compare_score(produced, replayed)
    produced = deepcopy(replayed)
    produced["matched_reference_choice_guards"]["accuracy"] = False
    with pytest.raises(ValueError, match="matched_reference_choice_guards"):
        compare_score(produced, replayed)
    replayed["per_repeat_J_delta"] = [-.04, -.02, .01]
    produced = deepcopy(replayed)
    produced["per_repeat_J_delta"][-1] = -.01
    with pytest.raises(ValueError, match="paired repeat differences"):
        compare_score(produced, replayed)


def test_completed_data_requires_matching_results_on_both_saved_workers(tmp_path):
    root = tmp_path / "wang_fit"
    session = root / "native" / "sessions" / "fresh" / "2026110201"
    trial = root / "native" / "trials" / "circuit" / "repeat-00"
    parameters = {"w_plus": 1.6}
    batches = [[{"index": i} for i in range(20)], [{"index": i} for i in range(20, 40)]]
    for gpu, items in enumerate(batches):
        batch = trial / f"batch-{gpu:04d}"
        worker = session / f"gpu{gpu}"
        proof = {"activity_sha256": str(gpu) * 64}
        write(batch / "verified.json", proof)
        write(worker / "command-00003.json", dict(
            mode="data", parameters=parameters, batches=[dict(
                items=items, path="/kaggle/working/wang_fit/" + batch.relative_to(root).as_posix(),
                slots=list(range(20)))]))
        write(worker / "result-00003.json", dict(ok=True, records=[proof]))
    audit_assignment([session], root, trial, parameters, batches)

    write(session / "gpu1" / "result-00003.json", dict(ok=True, records=[]))
    with pytest.raises(ValueError, match="data commands and results on both"):
        audit_assignment([session], root, trial, parameters, batches)


def test_hosted_audit_rejects_wrong_winner_and_final_acceptance(tmp_path):
    reference = dict(parameters={"w_plus": 1.7}, repeat_ids=list(range(10)),
                     joint_better_than={"reference": False, "no_image": True},
                     endpoints_within_pooled_human_margins={"choice_jsd": False})
    # Both candidates reduce pooled and paired error, but only one passes all
    # behavioral margins. The hosted protocol ranks it first.
    low_loss = dict(parameters={"w_plus": 1.6}, repeat_ids=[0, 1, 2],
                    J=1.0, per_repeat_J_delta=[-.1, -.2, .1],
                    complete_coverage=True, actual_native_objective=True, native_controls_eligible=True,
                    matched_reference_choice_guards={"choice_jsd": True},
                    joint_better_than={"reference": True, "no_image": True},
                    endpoints_within_pooled_human_margins={"choice_jsd": False})
    winner = dict(low_loss, parameters={"w_plus": 1.8}, J=1.1,
                  endpoints_within_pooled_human_margins={"choice_jsd": True})
    selection = dict(kind="paired_R3_candidate", parameters=winner["parameters"])
    state = dict(schema=SCHEMA, selection=selection, R3=[
        dict(parameters=score["parameters"], improved_pairs=2, eligible_to_lock=True)
        for score in (low_loss, winner)
    ])
    final = dict(selection=selection, reference_R10_report=reference,
                 status="accepted", accepted=True, recommended="locked_candidate")
    state["final"] = final
    locked = dict(winner, repeat_ids=list(range(10)))
    paired = [low_loss, winner]
    proof = audit_selection(tmp_path, state, paired, locked, reference)
    assert proof["verified_disposition"]["accepted"] is True

    state["R3"][1]["eligible_to_lock"] = False
    with pytest.raises(ValueError, match="lock eligibility"):
        audit_selection(tmp_path, state, paired, locked, reference)
    state["R3"][1]["eligible_to_lock"] = True

    with pytest.raises(ValueError, match="locked R10 identity"):
        audit_selection(tmp_path, state, paired, dict(locked, parameters=reference["parameters"]), reference)
    final["accepted"] = False
    with pytest.raises(ValueError, match="recommendation or acceptance"):
        audit_selection(tmp_path, state, paired, locked, reference)


def test_editor_zip_audit_keeps_snapshot_and_rejects_windows_aliases(tmp_path, monkeypatch):
    archive = tmp_path / "W0_wang_fit_outputs.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("wang_fit/source_identity.json", "{}")
        zipped.writestr("wang_fit/optimization/checkpoint.json", "{}")

    def audited(package, expected_sha256, root):
        assert (root / "source_identity.json").read_text() == "{}"
        assert (root / "optimization" / "checkpoint.json").read_text() == "{}"
        return {"verified_example": True}

    monkeypatch.setattr(review, "audit", audited)
    receipt = review.audit_zip(tmp_path / "package.bin", "fixture", archive)
    assert receipt["verified_example"] and receipt["snapshot_files"] == 2
    assert receipt["snapshot_archive_sha256"] == sha(archive)

    with ZipFile(archive, "a") as zipped:
        zipped.writestr("wang_fit/Optimization/other.json", "{}")
    with pytest.raises(ValueError, match="Ambiguous snapshot paths"):
        review.audit_zip(tmp_path / "package.bin", "fixture", archive)
