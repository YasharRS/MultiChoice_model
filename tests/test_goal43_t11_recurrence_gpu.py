from copy import deepcopy

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint, sha, write
from behavioral.research import goal43_t11_recurrence_gpu as worker
from decision import goal43_recurrence as switch
from decision import synaptic_precision_graph
from decision.synaptic_precision import SynapticCircuit


def manifest(tmp_path):
    rates = np.zeros((29, 20, 30, 3), dtype=np.float64)
    items = [dict(control="background") for _ in range(20)]
    rotating = []
    for slot in range(20):
        preferred = slot % 4 - 1
        if preferred < 0:
            rates[1, slot] = 40.
            rotating.append(dict(control="equal", preferred=-1))
        else:
            rates[1, slot] = 34.88
            rates[1, slot, :, preferred] = 50.24
            rotating.append(dict(control="preferred", preferred=preferred))
    rows = [dict(original_batch=3, phase="background_control", items=items),
            dict(original_batch=4, phase="rotating_control", items=rotating)]
    index = 0
    for batch in worker.SCIENCE:
        entries = [None]*20
        for slot in range(16 if batch <= 19 else 15):
            entries[slot] = dict(index=index, repeat=0, expected_slot=slot, split="test_noisy")
            rates[batch-3, slot] = index + 1
            index += 1
        rows.append(dict(original_batch=batch, phase=worker.DATA_PHASE, items=entries))
    rates[2, 19] = 50.  # Full historical anchor, an unowned visual slot masked for OFF.
    plan = dict(schema=worker.PLAN_SCHEMA, batches=rows,
                setting=dict(id="joint-2ea97de7c3e9", mapping_sha256=worker.MAPPING,
                             evidence_case="source_0", gain=16., contrast=.25, window_ms=1000.,
                             circuit=SynapticCircuit().to_dict()))
    plan["plan_sha256"] = fingerprint(plan)
    write(tmp_path/"plan.json", plan)
    np.savez(tmp_path/"programs.npz", physical_hz=rates)
    np.savez(tmp_path/"expected_counts.npz", **{f"{key}_{n}": np.empty(0) for n in worker.ANCHORS
                                               for key in worker.RAW_FIELDS})
    files = {name: sha(tmp_path/name) for name in ("plan.json", "programs.npz", "expected_counts.npz")}
    write(tmp_path/"manifest.json", dict(schema=worker.CAPSULE_SCHEMA, files=files))
    return dict(native_plan=plan, tasks=[worker.TASK], n_choices=3, native_seed=worker.SEED,
                native_execution=worker.BACKEND, required_GPU_workers=2,
                expected_checkpoint_sha256={worker.TASK: worker.CHECKPOINT}, save_reserve_seconds=300,
                human_data_uploaded=False, human_fitting=False, snn_training=False, recurrent_fitting=False,
                t11_attribution_manifest_sha256=sha(tmp_path/"manifest.json"))


def test_exact_original_slot_and_on_anchor_mask(tmp_path):
    job = manifest(tmp_path)
    capsule = worker.Frozen(job, tmp_path)
    batch, on, on_schedule = capsule.batch_input(5, "ON")
    _, off, off_schedule = capsule.batch_input(5, "OFF")
    valid = worker.valid_slots(batch)
    np.testing.assert_array_equal(on[valid], off[valid])
    np.testing.assert_array_equal(on_schedule[:, valid], off_schedule[:, valid])
    assert np.all(on_schedule[500:10500, 19] == 50.)
    assert not off_schedule[:, 19].any()
    with pytest.raises(ValueError, match="Extra ON"):
        capsule.batch_input(6, "ON")
    bad = deepcopy(job)
    bad["native_plan"]["batches"][2]["items"][0]["expected_slot"] = 1
    plan = bad["native_plan"]
    plan["plan_sha256"] = fingerprint({key: value for key, value in plan.items() if key != "plan_sha256"})
    with pytest.raises(ValueError, match="misaligned"):
        worker.validate_job(bad)


def test_original_graph_and_switches():
    path = synaptic_precision_graph.__file__
    assert sha(path) == switch.GRAPH_SHA256
    assert switch.switched_source(path).count("recurrent_ampa") == 3
    physical = SynapticCircuit(nmda_conductance_scale=.95, inhibition_scale=1.02)
    assert switch.physical_switches(physical, "ON") == dict(recurrent_ampa=1., fit_nmda_conductance=.95, fit_inhibition=1.02)
    assert switch.physical_switches(physical, "OFF") == dict(recurrent_ampa=0., fit_nmda_conductance=0., fit_inhibition=0.)


def test_nominal_gate_keeps_silence_and_ties_separate(tmp_path):
    job = manifest(tmp_path)
    counts = np.zeros((20, 3, 30000), dtype=np.uint32)
    clock = np.arange(30000)*.1
    np.savez_compressed(tmp_path/"blank.npz", pool_counts=counts, time_ms=clock)
    for slot in range(20):
        preferred = slot % 4 - 1
        if preferred >= 0:
            counts[slot, preferred, 500:10500:20] = 10
        else:
            counts[slot, :, 500:10500:20] = 10
    np.savez_compressed(tmp_path/"rotating.npz", pool_counts=counts, time_ms=clock)
    cases = {3:tmp_path/"blank.npz", 4:tmp_path/"rotating.npz"}
    output = worker.check_nominal(cases, cases, job["native_plan"]["batches"][:2])
    for arm in output.values():
        assert arm["eligible"] and arm["blank"]["unique"] == 0
        assert arm["blank"]["accumulated_timeouts"] == 20
        assert arm["rotating"]["accumulated_ties"] == 5 and arm["rotating"]["accumulated_timeouts"] == 0
        assert arm["rotating"]["preferred"]["recall"] == [1., 1., 1.]
