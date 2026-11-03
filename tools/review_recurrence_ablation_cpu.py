"""Independent original-dense audit of the true recurrence-off CPU control.

Never import the producer's snapshot/slicing/comparison helpers. Use the original
dense graph, explicitly zero its E weights and disable its two GABA synapses.
Save the new oracle arrays; no human outcomes or behavioral fitting are read.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
from dataclasses import replace
from pathlib import Path
import argparse
import ast
import gc
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.model import build_network
from decision.validation import _snapshot, TOLERANCES
from tools.nmda_charge_image_api import read, bind, sha
from tools.kaggle_parallel_vision import write_json


def compare(left, right, dt_ms):
    """Reimplement the immutable physical acceptance in a separate reviewer."""
    failures, errors = [], {}
    if set(left) != set(right):
        return dict(passed=False, failures=["different snapshot fields"], max_abs_errors={})
    for name in sorted(left):
        a, b = np.asarray(left[name]), np.asarray(right[name])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            failures.append(name + ": shape/nonfinite")
            continue
        if name.endswith("_spike_times_ms"):
            ta, tb = np.rint(a / dt_ms), np.rint(b / dt_ms)
            valid = (np.array_equal(ta, tb)
                and np.max(np.abs(a - ta * dt_ms), initial=0.) <= TOLERANCES["time_atol_ms"]
                and np.max(np.abs(b - tb * dt_ms), initial=0.) <= TOLERANCES["time_atol_ms"])
        elif name.endswith("_indices") or name == "pool_counts":
            valid = np.array_equal(a, b)
        else:
            time_field = "times_ms" in name
            atol = (TOLERANCES["voltage_atol_mV"] if name.endswith("V_mV") else
                    TOLERANCES["time_atol_ms"] if time_field else TOLERANCES["dimensionless_atol"])
            rtol = 0. if time_field else TOLERANCES["relative"]
            valid = np.all(np.abs(a - b) <= atol + rtol * np.abs(a))
            errors[name] = float(np.max(np.abs(a - b), initial=0.))
        if not valid:
            failures.append(name + ": original physical tolerance exceeded")
    return dict(passed=not failures, failures=failures, max_abs_errors=errors)


def part(snapshot, cfg, slot):
    """Independent selection of a replica's spikes and monitored states."""
    out = {"pool_times_ms": snapshot["pool_times_ms"],
           "pool_counts": snapshot["pool_counts"][slot:slot+1]}
    for prefix, count in (("e", cfg.n_e), ("i", cfg.n_i)):
        low, high = slot * count, (slot+1) * count
        spike_idx = snapshot[prefix + "_spike_indices"]
        spikes = (spike_idx >= low) & (spike_idx < high)
        out[prefix + "_spike_indices"] = spike_idx[spikes] - low
        out[prefix + "_spike_times_ms"] = snapshot[prefix + "_spike_times_ms"][spikes]
        state_idx = snapshot[prefix + "_state_indices"]
        states = (state_idx >= low) & (state_idx < high)
        out[prefix + "_state_indices"] = state_idx[states] - low
        for key, value in snapshot.items():
            if key.startswith(prefix + "_state_") and not key.endswith("_indices"):
                out[key] = value if key.endswith("_times_ms") else value[states]
    return out


def graph_scope():
    """Remove only the declared switch terms and compare the complete AST."""
    old = (ROOT / "decision/nmda_conductance_graph.py").read_text(encoding="utf-8")
    new = (ROOT / "decision/recurrence_ablation_graph.py").read_text(encoding="utf-8")
    removals = [
        ("build_recurrence_graph(", "build_nmda_graph(", 1),
        ("    fit_recurrent_E : 1 (constant)\n", "", 1),
        ("    fit_recurrent_I : 1 (constant)\n", "", 1),
        ("    E.fit_recurrent_E = I.fit_recurrent_E = 1.\n", "", 1),
        ("    E.fit_recurrent_I = I.fit_recurrent_I = 1.\n", "", 1),
        ("fit_recurrent_E*", "", 4),
        ("fit_recurrent_I*", "", 2),
        ("*fit_recurrent_I_post", "", 1),
    ]
    for token, replacement, count in removals:
        if new.count(token) != count:
            raise ValueError("Unexpected graph change: " + token)
        new = new.replace(token, replacement)
    if ast.dump(ast.parse(old), include_attributes=False) != ast.dump(ast.parse(new), include_attributes=False):
        raise ValueError("Undeclared change outside recurrence switches")
    return dict(passed=True, entire_retained_graph_AST_equal_after_only_declared_switches=True)


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key].copy() for key in arrays.files}


def original_dense(cfg, fixture, slot, e_on, i_on):
    """Oracle built from decision.model, with no ablation module dependency."""
    import brian2 as br
    one = replace(cfg, batch_size=1)
    tapes = {}
    for name, count in (("background_e", cfg.n_e), ("background_i", cfg.n_i)):
        indices = fixture[name + "_indices"]
        keep = (indices >= slot * count) & (indices < (slot+1) * count)
        tapes[name] = (indices[keep] - slot * count, fixture[name + "_times_ms"][keep])
    tapes["stimulus_e"] = None
    schedule = RateSchedule(fixture["rates"][:, slot:slot+1])
    model = build_network(one, implementation="dense", stimulus_rates_hz=schedule,
                          replay=tapes, monitor_state=True)
    for name in ("ampa_ee", "ampa_ei", "nmda_ee", "nmda_ei"):
        if not e_on:
            model.objects[name].w[:] = 0.
    for name in ("gaba_ie", "gaba_ii"):
        model.objects[name].active = bool(i_on)
    transmission = dict(E_weights_nonzero={name: int(np.count_nonzero(model.objects[name].w[:]))
        for name in ("ampa_ee", "ampa_ei", "nmda_ee", "nmda_ei")},
        GABA_active={name: bool(model.objects[name].active) for name in ("gaba_ie", "gaba_ii")})
    model.E.V = fixture["initial_e"][slot*cfg.n_e:(slot+1)*cfg.n_e] * br.mV
    model.I.V = fixture["initial_i"][slot*cfg.n_i:(slot+1)*cfg.n_i] * br.mV
    model.run()
    result = _snapshot(model)
    del model
    gc.collect()
    return result, transmission


def review(registration):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    for name, digest in reg["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Registered reviewer/original graph changed: " + name)
    producer_path = Path(reg["producer"]["path"])
    if bind(producer_path) != reg["producer"]:
        raise ValueError("CPU producer report changed")
    producer = read(producer_path)
    if not producer["passed"] or producer["status"] != "verified_CPU_only":
        raise ValueError("Producer technical proof did not finish")
    for name, digest in producer["source_hashes"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Completed producer source changed")
    old_spec = producer["retained_CPU_reference"]
    if bind(old_spec["path"]) != old_spec:
        raise ValueError("Retained CPU fixture identity changed")
    old = read(old_spec["path"])
    if not old["passed"]:
        raise ValueError("Retained CPU proof failed")
    for name, digest in old["source_hashes"].items():
        if sha(ROOT / "decision" / name) != digest:
            raise ValueError("Retained physics source changed")
    out = Path(reg["output"])
    if out.exists():
        raise FileExistsError("Preserve every independent review attempt")
    out.mkdir(parents=True)
    report = dict(schema="independent_original_dense_recurrence_ablation_CPU_review_v29",
        status="running", passed=True, registration=bind(registration), producer=bind(producer_path),
        graph_scope=graph_scope(), cases={}, original_physical_tolerances=TOLERANCES,
        original_dense_has_no_ablation_module_dependency=True, human_outcomes_read=False,
        new_human_fits=0, new_GPU_jobs=0, behavioral_or_recurrence_necessity_established=False)
    for k in (3, 4):
        cfg = WangConfig(**old["cases"][str(k)]["config"])
        if cfg.n_e + cfg.n_i != 2000 or cfg.batch_size != 2 or cfg.dt_ms != .1 or cfg.duration_ms != 10:
            raise ValueError("Fixture scope changed")
        spec = old["cases"][str(k)]["files"]["fixture.npz"]
        fixture_path = Path(old_spec["path"]).parent / spec["path"]
        if sha(fixture_path) != spec["sha256"]:
            raise ValueError("Original external drives/initial conditions changed")
        fixture = load(fixture_path)
        folder = out / ("K" + str(k))
        folder.mkdir()
        values, checked = {}, {}
        for name, item in producer["cases"][str(k)]["files"].items():
            path = producer_path.parent / item["path"]
            if sha(path) != item["sha256"]:
                raise ValueError("Stored producer array changed")
            values[Path(name).stem] = load(path)
        for name, arrays in values.items():
            if name.startswith("retained_"):
                previous = old["cases"][str(k)]["files"][name.removeprefix("retained_") + ".npz"]
                path = Path(old_spec["path"]).parent / previous["path"]
                if sha(path) != previous["sha256"]:
                    raise ValueError("Retained population oracle changed")
                checked[name + "_original_population"] = compare(load(path), arrays, cfg.dt_ms)
        for name in ("off100", "off75", "E_only_cut"):
            checked[name + "_zero_NMDA"] = dict(passed=all(
                np.count_nonzero(values[name][field]) == 0 for field in ("e_state_gen", "i_state_gen")))
        for name in ("off100", "off75", "I_only_cut"):
            checked[name + "_zero_GABA"] = dict(passed=all(
                np.count_nonzero(values[name][field]) == 0 for field in ("e_state_gi", "i_state_gi")))
        checked["off_external_AMPA_positive"] = dict(passed=all(
            np.count_nonzero(values["off100"][field]) > 0 for field in ("e_state_gea", "i_state_gea")))
        checked["off_NMDA_no_voltage_spike_effect"] = compare(
            {n: a for n, a in values["off100"].items() if not n.endswith("_spre")},
            {n: a for n, a in values["off75"].items() if not n.endswith("_spre")}, cfg.dt_ms)
        for slot in (0, 1):
            for name, e_on, i_on in (("on", True, True), ("off", False, False)):
                if time.monotonic() - tick > reg["operational_watchdog_seconds"]:
                    raise TimeoutError("Independent CPU-review operational watchdog")
                print("ABLATION_REVIEW " + json.dumps(dict(task=k, slot=slot, original_dense=name)), flush=True)
                dense, transmission = original_dense(cfg, fixture, slot, e_on, i_on)
                np.savez_compressed(folder / (name + "_slot" + str(slot) + ".npz"), **dense)
                for population in ("retained_default", "off100", "mixed_on_off", "mixed_off_on"):
                    is_on = (population == "retained_default" or
                        population == "mixed_on_off" and slot == 0 or
                        population == "mixed_off_on" and slot == 1)
                    if is_on == e_on:
                        checked[population + "_slot" + str(slot) + "_original_dense"] = compare(
                            dense, part(values[population], cfg, slot), cfg.dt_ms)
                checked[name + "_slot" + str(slot) + "_transmission"] = dict(
                    passed=all((n > 0) == e_on for n in transmission["E_weights_nonzero"].values())
                        and all(v == i_on for v in transmission["GABA_active"].values()), **transmission)
        for name, e_on, i_on in (("E_only_cut", False, True), ("I_only_cut", True, False)):
            print("ABLATION_REVIEW " + json.dumps(dict(task=k, slot=0, original_dense=name)), flush=True)
            dense, transmission = original_dense(cfg, fixture, 0, e_on, i_on)
            np.savez_compressed(folder / (name + "_slot0.npz"), **dense)
            checked[name + "_original_dense"] = compare(dense, part(values[name], cfg, 0), cfg.dt_ms)
            checked[name + "_transmission"] = dict(
                passed=all((n > 0) == e_on for n in transmission["E_weights_nonzero"].values())
                    and all(v == i_on for v in transmission["GABA_active"].values()), **transmission)
        report["cases"][str(k)] = dict(config=cfg.to_dict(), original_fixture=bind(fixture_path),
            files={p.name: bind(p) for p in folder.glob("*.npz")}, checks=checked,
            passed=all(v["passed"] for v in checked.values()))
        report["passed"] &= report["cases"][str(k)]["passed"]
        report.update(actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
        write_json(out / "review.json", report)
    report.update(status="verified_CPU_only" if report["passed"] else "failed_CPU_review",
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(out / "review.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    value = review(args.registration)
    print(json.dumps(dict(status=value["status"], passed=value["passed"])))
    raise SystemExit(0 if value["passed"] else 2)
