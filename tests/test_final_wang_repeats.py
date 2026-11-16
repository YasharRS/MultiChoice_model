from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from behavioral.research import final_wang_repeats_native as native
from decision.config import WangConfig
from tools import build_final_wang_repeats as builder
from tools import collect_final_wang_repeats as collector
from tools.protected_kinetic_api import bind, read


def test_one_compiled_seed_covers_both_W0_repeats_but_not_two_distinct_seeds():
    rows = []
    for repeat in (1, 2):
        rows.extend(dict(index=(slot+repeat)%20, repeat=repeat, native_seed=123, batch=repeat, slot=slot,
                         physical_native_path=dict(ref="local/test", version=1, batch=repeat, seed=123, slot=slot))
                    for slot in range(20))
    assert len(builder.grouped_reference(rows)) == 2
    changed = deepcopy(rows)
    for row in changed[20:]:
        row["native_seed"] = row["physical_native_path"]["seed"] = 124
    with pytest.raises(ValueError, match="one actual compiled seed"):
        builder.grouped_reference(changed)


def test_uint8_activity_is_lossless_and_checked_before_decoding():
    cfg = WangConfig(4, batch_size=20, seed=123, stim_on_ms=50, stim_off_ms=1050)
    raw = dict(pool_counts=np.zeros((20,4,30000), dtype=np.uint8), time_ms=np.arange(30000)*.1)
    old = dict(decision_readout=dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                     dwell_ms=50., gate_fraction=0.))
    assert collector.decode_counts(raw, cfg, old)["timeout"].all()
    tipped = deepcopy(raw)
    tipped["pool_counts"][0,0,500:10000:5] = 20
    assert collector.decode_counts(tipped, cfg, old)["choice"][0] == 0
    tipped["pool_counts"][0,0,9000] = 241
    with pytest.raises(ValueError, match="Lossless native count"):
        collector.decode_counts(tipped, cfg, old)


def test_t11_partial_reference_uses_only_proof_for_repeats_one_and_two(tmp_path, monkeypatch):
    groups = [list(range(start, start+20)) for start in range(0, 540, 20)]
    old = [[dict(index=i, repeat=0, native_seed=123, slot=i%20) for i in indices] for indices in groups]
    receipt = dict(registered=True)
    center = dict(parameters="locked")
    origin = (None, center, None, old, None, receipt)
    reg = tmp_path/"registration.json"
    builder.prior.write_json(reg, dict(original=receipt, exact_circuit=center))
    prep = []
    for i, ids in enumerate(((1,2,3), (4,5,6), (7,8,9))):
        f = tmp_path/f"prep{i}.json"
        builder.prior.write_json(f, dict(repeat_ids=list(ids)))
        prep.append(bind(f))
    index = tmp_path/"index.json"
    builder.prior.write_json(index, dict(registration=bind(reg), preparations=prep))
    calls = []

    def shard(reference, registration, received_origin):
        calls.append(reference)
        return [dict(index=i, repeat=r, native_seed=123+r, slot=i%20) for i in range(540) for r in (1,2,3)], dict(repeats=[1,2,3])

    monkeypatch.setattr(collector.t11.build, "original", lambda: origin)
    monkeypatch.setattr(collector.t11, "collect_shard", shard)
    out = collector.t11_reference(index, tmp_path/"reference", tier=3)
    verification = read(out["path"])
    assert calls == prep[:1] and verification["schema"] == collector.T11_SLICE
    assert verification["repeat_ids"] == [0,1,2] and verification["native_paths"] == 1620
    assert max(row["repeat"] for row in builder.read_rows(verification["endpoints"])) == 2


def test_repeat_worker_attests_emitted_seed_and_does_not_recompile_per_batch():
    text = builder.render_worker().decode()
    assert "seed=job['native_seed']" in text and "compile_seed_receipt(build, folder, cfg)" in text
    assert text.count("build_with_verified_standard(br.device, build, run=False)") == 1
    assert "def evaluate(i, destination)" in text
    assert text.index("build_with_verified_standard(br.device, build, run=False)") < text.index("def evaluate(i, destination)")
