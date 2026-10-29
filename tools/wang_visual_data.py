"""Hash-bound, local-only data access for Wang explanatory figures and GIFs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

COLORS = ("#2563eb", "#f97316", "#16a34a", "#a855f7")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def contrast_basis(k):
    """Orthonormal Helmert columns: remove only the shared rate component.

    Coordinates retain Hz units. They are neither probabilities nor a potential.
    The 4-pool projection has three dimensions and discards the common mode;
    companion absolute-rate plots retain the information used by the readout.
    """
    if k not in (3, 4):
        raise ValueError("Expected three or four pools")
    basis = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(k - 1):
        denominator = np.sqrt((j + 1) * (j + 2))
        basis[:j + 1, j] = 1 / denominator
        basis[j + 1, j] = -(j + 1) / denominator
    return basis


def sensory_inputs(case, times):
    """Designed added sensory PG mean rates, never invented input spikes."""
    times = np.asarray(times, dtype=np.float64)
    config = case.get("config", case.get("metadata", {}))
    onset = config.get("stim_on_ms", 50.0)
    offset = config.get("stim_off_ms", 2000.0)
    active = (times >= onset) & (times < offset)
    return np.asarray(case["condition"]["rates_hz"], dtype=np.float64)[:, None] * active


def state_coordinates(rates, k):
    """Last axis is the pool axis; K3 full rates, K4 relative-rate coordinates."""
    rates = np.asarray(rates)
    if rates.shape[-1] != k:
        raise ValueError("Last axis must contain all pool rates")
    return rates if k == 3 else rates @ contrast_basis(k)


def decision_tick(case, replica):
    time = float(case["readout"]["crossing_time_ms"][replica])
    if not np.isfinite(time):
        return None
    ticks = case["time_ms"]
    index = int(np.searchsorted(ticks, time))
    if index == len(ticks) or not np.isclose(ticks[index], time, rtol=0, atol=1e-7):
        raise ValueError("Recorded decision is not aligned to a simulation tick")
    return index


class PilotData:
    def __init__(self, comparison_path):
        self.comparison_path = Path(comparison_path).resolve()
        self.comparison = json.loads(self.comparison_path.read_text(encoding="utf-8"))
        if (self.comparison.get("schema") != "wang_verified_comparison_v1" or
                self.comparison.get("status") != "complete"):
            raise ValueError("Explanatory exports require a complete verified pilot")
        self.jobs = {job["n_choices"]: job for job in self.comparison["jobs"]}
        if set(self.jobs) != {3, 4}:
            raise ValueError("Expected both frozen Wang pilots")
        self.inventories, self.files, self.used, self.cache = {}, {}, {}, {}
        for k, job in self.jobs.items():
            if job.get("verification_status") != "verified" or job.get("scientific_status") != "complete":
                raise ValueError("Each source job must be independently verified complete")
            inventory = Path(job["inventory"])
            if sha256(inventory) != job["inventory_sha256"]:
                raise ValueError("Artifact inventory changed since independent verification")
            report = json.loads(inventory.read_text(encoding="utf-8"))
            if report["ref"] != job["ref"] or report["version_number"] != job["version"]:
                raise ValueError("Artifact inventory belongs to another notebook version")
            self.inventories[k] = report
            self.files[k] = {item["name"]: item for item in report["files"]}

    def artifact(self, k, name):
        item = self.files[k][name]
        path = Path(item["local_path"])
        if item.get("backup_status") not in ("verified", "downloaded") or sha256(path) != item["sha256"]:
            raise ValueError("Saved output integrity changed: " + name)
        self.used[f"K{k}/{name}"] = dict(path=str(path), sha256=item["sha256"])
        return path

    def load_case(self, k, condition_id):
        key = (k, condition_id)
        if key in self.cache:
            return self.cache[key]
        record = next(case for case in self.jobs[k]["cases"] if case["condition"]["id"] == condition_id)
        prefix = "wang_outputs/cases/" + condition_id + "/"
        summary = json.loads(self.artifact(k, prefix + "summary.json").read_text(encoding="utf-8"))
        with np.load(self.artifact(k, prefix + "activity.npz"), allow_pickle=False) as arrays:
            times = arrays["time_ms"].copy()
            rates = arrays["causal_rates_hz"].copy()
            raster = {name: arrays["raster_" + name].copy() for name in
                      ("indices", "times_ms", "trial_ids", "pool_ids")}
            raster_i = {name: arrays["raster_i_" + name].copy() for name in
                        ("indices", "times_ms", "trial_ids", "pool_ids")}
        with np.load(self.artifact(k, prefix + "readout.npz"), allow_pickle=False) as arrays:
            readout = {name: arrays[name].copy() for name in arrays.files}
        if rates.shape != (20, k, 30000) or not np.isfinite(rates).all() or np.any(rates < 0):
            raise ValueError("Incomplete or invalid saved population rates")
        if not np.allclose(times, np.arange(30000) * .1, rtol=0, atol=1e-8):
            raise ValueError("Unexpected simulation time grid")
        if np.any(raster["trial_ids"] != 0) or np.any(raster_i["trial_ids"] != 0):
            raise ValueError("The recorded neuron raster must be explicitly replica 0 only")
        result = dict(n_choices=k, condition=record["condition"], summary=summary,
                      config=summary["config"], metadata=summary.get("metadata", {}),
                      time_ms=times, rates_hz=rates, readout=readout, raster=raster, raster_i=raster_i)
        for replica in range(20):
            decision_tick(result, replica)
        self.cache[key] = result
        return result

    def provenance(self):
        return dict(run_id=self.comparison["run_id"], comparison=str(self.comparison_path),
                    comparison_sha256=sha256(self.comparison_path),
                    shared_code_sha256=self.comparison["shared_code_sha256"],
                    source_files=self.used, new_simulations=False, inputs_are_recorded_spikes=False,
                    sensory_display="Designed extra Poisson mean rate per selective neuron; background remains active",
                    output_display="Saved 50 ms trailing causal population rate; no extra smoothing",
                    decision_rule="First strict >25 Hz crossing after 50 ms, at original 0.1 ms precision",
                    raster_scope="Only replica 0 was recorded at neuron resolution",
                    trajectory_K3="Full three population rates, in Hz",
                    trajectory_K4="Orthonormal Helmert projection of four rates, in Hz; common mode omitted",
                    limitations="20 replicas per case; shared random streams across cases; no vision or human fitting")
