from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pytest

from tools import build_joint_conv3_wang_native as builder
from tools.collect_joint_conv3_wang_native import verify_binned_receipt
from tools.protected_kinetic_api import read


WORK = Path(__file__).resolve().parents[2] / "work"
PANEL = WORK / "pooled_human_fit_20261113_v47/panel_01.json"
CONNECTORS = WORK / "conv3_wang_joint_fit_20261113_01/channel_pooled"
RATES_WORKER_SHA = "5f546e27d8b896f6a5f8b248ec1ba4c433f364d8711ad5bb10c76f94e3b0bf28"


def test_original_rate_worker_is_unchanged_when_binned_workers_are_available():
    name, source, sources = builder.render_phase_worker("screen")
    assert name == builder.WORKER
    assert sha256(source).hexdigest() == RATES_WORKER_SHA
    assert "decision/conv3_binned_event_input.py" not in sources
    _, event_source, event_files = builder.render_phase_worker("screen", "events")
    assert "decision/conv3_binned_event_input.py" in event_files
    assert "attach_pair(model)" in event_source.decode()
    assert RATES_WORKER_SHA != sha256(event_source).hexdigest()


@pytest.mark.parametrize(("delivery", "slug"), (("events", "events"), ("routed_rate", "routed-rate")))
def test_binned_screen_reuses_original_worker_with_shared_clock(delivery, slug):
    path = WORK / f"kaggle_parallel_vision/joint-c3w-4class-kinetics-{slug}-20261113t135250z/preparation.json"
    if not path.is_file():
        pytest.skip("Requires the original submitted package")
    prep = read(path)
    name, worker, sources = builder.render_phase_worker("screen", delivery)
    with ZipFile(prep["source_bundle"]["path"]) as bundle:
        assert worker == bundle.read(name)
        clock_source = "decision/conv3_binned_event_input.py"
        legacy_circuit = "behavioral/research/joint_conv3_wang_native.py"
        # The original submission predates explicit fitted circuits.
        assert sha256(bundle.read(legacy_circuit)).hexdigest() == (
            "f2dfc6bafd5a2d4301b7bd29b0eefac655306711046ccdd34d7c97b3fc608f9d")
        assert all((builder.ROOT / source).read_bytes() == bundle.read(source)
                   for source in sources if source not in {clock_source, legacy_circuit})
        assert b"dt=config.dt_ms * br.ms, when=" in bundle.read(clock_source)
        assert b"clock=model.E.clock, when=" in (builder.ROOT / clock_source).read_bytes()
    name, worker, sources = builder.render_phase_worker("confirm", delivery)
    assert name == builder.BINNED_CONFIRM_WORKER
    assert "behavioral/research/joint_conv3_wang_binned_confirm.py" in sources
    assert "event_payload(capsule, batch, cfg, job, e * gain)" in worker.decode()


@pytest.mark.parametrize(("task","expected_candidate","expected_new_reference"), (
    ("3class",270,80),
    ("4class",360,0),
))
def test_actual_confirmation_groups_match_previously_audited_streams(task, expected_candidate, expected_new_reference):
    connector = CONNECTORS / f"{task}_connector.json"
    if not all(path.is_file() for path in (PANEL,connector,builder.CONFIRM_AUDIT,builder.OLD_INPUTS)):
        pytest.skip("Requires the exact archived research environment")
    rates = builder.rates_payload(task,PANEL,connector,.2,1.,"confirm")
    audit = read(builder.CONFIRM_AUDIT)["tasks"][task]
    plan = builder.make_plan(read(builder.OLD_INPUTS)["tasks"][task],rates,"competition","a1"*32,audit)
    counts = plan["coverage"]
    assert (counts["candidate_paths"], counts["new_reference_paths"]) == (expected_candidate,expected_new_reference)
    assert counts["native_data_paths"] == expected_candidate + expected_new_reference
    observed = {(row["index"], row["repeat"]): row["slot"] for row in audit["matched_streams"]}
    for batch in plan["batches"][4:]:
        for slot, item in enumerate(batch["items"]):
            if item is not None:
                assert slot == observed[item["index"],item["repeat"]]

    from behavioral.pilot.common import fingerprint
    from behavioral.research import joint_conv3_wang_binned_confirm as binned_confirm

    original = builder.confirmation.dispatch(plan)
    plan.pop("plan_sha256")
    plan.update(stage=binned_confirm.DATA, native_execution=binned_confirm.BACKEND)
    counts["delivery"] = "events"
    for batch in plan["batches"][4:]:
        batch["phase"] = binned_confirm.DATA
    plan["plan_sha256"] = fingerprint(plan)
    paired = binned_confirm.dispatch(plan)
    assert original["batches_by_gpu"] == paired["batches_by_gpu"]
    refs = [batch for batch in plan["batches"][4:]
            if batch["setting"]["evidence_case"] == binned_confirm.REFERENCE_CASE]
    assert sum(item is not None for batch in refs for item in batch["items"]) == expected_new_reference
    if refs:
        from decision.config import WangConfig

        cfg = WangConfig(int(task[0]), stim_on_ms=50., stim_off_ms=1050.)
        event, rate = binned_confirm.event_payload(None, refs[0], cfg, None, None)
        assert not event.any() and not rate.any()
        assert binned_confirm.physical_parameters(plan, refs[0]) == builder.contract.reference_parameters(task)


def test_routed_candidate_compact_arrays_are_hash_verified():
    event, rate = (np.full((32,9), n, dtype=np.float64) for n in (0,1))
    names = ("wang_conv3_event_values.values","wang_conv3_rate_values.values")
    receipts = [
        dict(variable=name, kind="TimedArray", shape=list(value.shape), dtype="float64",
             sha256=sha256(value.tobytes()).hexdigest(), bytes=value.nbytes, exact_official_serialized_bytes=True)
        for name, value in zip(names,(event,rate),strict=True)
    ]
    receipts.append(dict(variable="protected TimedArray"))

    class Inventory:
        def json(self, _):
            return {"arrays": receipts}

    def protected_verifier(inv, path, parameters, schedule):
        return inv.json(path)["arrays"]

    assert verify_binned_receipt(protected_verifier,Inventory(),"receipt",None,None,(event,rate)) == [receipts[-1]]
    receipts[1]["sha256"] = "0"*64
    with pytest.raises(ValueError, match="Binned event or routed rate bytes differ"):
        verify_binned_receipt(protected_verifier,Inventory(),"receipt",None,None,(event,rate))
