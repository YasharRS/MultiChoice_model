"""One prospectively registered sparse-observation native BO continuation.

The original completed loop and scientific results are immutable. This driver
spends only the three remaining physical points per task, then stops after
full native preservation, ownTRAIN scoring and independent review. It never
fills missing behavioral losses for failed nominal controls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import run_goal37_recurrence_loop as retained
from tools.protected_kinetic_api import bind, read
from tools.kaggle_parallel_vision import safe_message, state_lock, write_json

WORK = ROOT.parent / "work"
OPTIMIZER = "goal37_recurrence_feasibility_optimizer"
BUILDER = "build_goal37_recurrence_feasibility_jobs"


def nominal_observation(bank_path, item):
    """Reuse independently decoded native controls; never infer them from J."""
    bank_path = Path(bank_path).resolve()
    bank = read(bank_path)
    score = read(retained.checked(item["measurement"]))
    review = read(retained.checked(item["independent_review"]))
    if (bank.get("status") != "verified" or bank.get("held_human_outcomes_read") is not False
            or score["native_bank"] != bind(bank_path) or review.get("native_bank") != bind(bank_path)
            or review.get("measurement") != item["measurement"] or review.get("status") != "verified"
            or score["task"] != item["task"] or score["trial_index"] != item["trial_index"]
            or score["registration"] != bank["registration"]):
        raise ValueError("Exact independently reviewed native controls and behavioral point required")
    matches = [entry for entry in bank["candidates"] if entry["task"] == score["task"]
               and entry["parameter_key"] == score["parameter_key"]]
    if len(matches) != 1:
        raise ValueError("One actual physical point must own the controls")
    entry = matches[0]
    point = entry["recurrence_point"]
    if (entry["unit_point"] != score["unit_point"] or entry["parameters"] != score["parameters"]
            or point["trial_index"] != score["trial_index"]
            or point["evaluation_key"] != score["evaluation_key"]
            or entry["readout_eligible"] != score["native_controls_eligible"]):
        raise ValueError("Nominal evidence cannot move between circuits or reservations")
    job, = [row for row in bank["jobs"] if row["job"] == entry["job"]]
    retained.checked(job["inventory"])
    retained.checked(bank["collector"])
    preferred, background, k = entry["preferred_control"], entry["background_crossings"], int(score["task"][0])
    values = [preferred["unique_fraction"], preferred["preferred_accuracy"], *preferred["recall"]]
    if (type(background) is not int or not 0 <= background <= 20 or len(preferred["recall"]) != k
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in values)):
        raise ValueError("Complete actual nominal-control geometry required")
    margin = max((background - 1) / 20., .5 - preferred["unique_fraction"],
                 1 / k - preferred["preferred_accuracy"] + 1e-12, 1e-12 - min(preferred["recall"]))
    if (margin <= 0) != entry["readout_eligible"]:
        raise ValueError("The unchanged nominal gate and continuous margin disagree")
    return dict(trial_index=score["trial_index"], parameter_key=score["parameter_key"],
        unit_point=score["unit_point"], parameters=score["parameters"], status=score["status"],
        measurement=item["measurement"], independent_review=item["independent_review"],
        native_bank=bind(bank_path), entry_job=entry["job"], inventory=job["inventory"],
        collector=bank["collector"], background_crossings=background, preferred_control=preferred,
        nominal_margin=margin, nominal_controls_eligible=entry["readout_eligible"],
        actual_control_replay_passed=True, no_assumed_or_synthetic_margin=True,
        source="derived_from_independently_replayed_native_collector", new_simulations=0)


def policy_registration(path):
    reg = retained.registration(path)
    policy = reg.get("proposal_policy", {})
    if (policy.get("schema") != "goal37_sparse_nominal_feasibility_policy_v1"
            or policy.get("max_remaining_points_per_task") != 3
            or policy.get("maximum_continuation_waves") != 1
            or policy.get("missing_behavioral_values_imputed") is not False):
        raise ValueError("A distinct bounded, non-imputing prospective BO policy is required")
    retained.checked(policy["parent_scientific_registration"])
    retained.checked(policy["native_data"])
    retained.checked(policy["independent_wave_review"])
    for task in retained.TASKS:
        retained.checked(policy["parent_states"][task])
    return reg


class FeasibilityLoop(retained.Loop):
    def __init__(self, path, output):
        policy_registration(path)
        # Only deterministic CPU/Brian2 fixtures use the already validated
        # NumPy2 runtime. Behavioral fitting and Ax retain their own runtimes.
        from tools.run_goal37_recurrence_runtime import environment, CPU
        environment()
        retained.INTERPRETERS["cpu_validation"] = CPU
        super().__init__(path, output)

    def step(self, key, module, arguments, *, interpreter="api", **kwargs):
        policy_registration(self.path)
        if module == BUILDER:
            if interpreter != "numerical":
                raise ValueError("Unexpected CPU preparation runtime request")
            interpreter = "cpu_validation"
        return super().step(key, module, arguments, interpreter=interpreter, **kwargs)

    def score_one(self, wave, bank, task, candidate):
        item = super().score_one(wave, bank, task, candidate)
        item["nominal_observation"] = nominal_observation(bank, item)
        return item

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with state_lock(self.state_path):
            if self.state_path.exists():
                self.state = read(self.state_path)
                if self.state.get("registration") != bind(self.path):
                    raise ValueError("Cannot reuse another continuation output")
                if self.state.get("status") == "finite_block_complete":
                    for item in self.state.get("measurements", []):
                        retained.checked(item["measurement"])
                        retained.checked(item["independent_review"])
                    return 0
            else:
                self.state = dict(schema="goal37_finite_native_recurrence_loop_v1",
                    policy="sparse_nominal_feasibility_continuation", registration=bind(self.path),
                    steps={}, waves=[], measurements=[], started_at=retained.now(), goal_complete=False,
                    prior_costs=self.reg["prior_costs"], new_native_objective_observations=0,
                    new_native_point_reviews=0, original_waves_preserved=True)
            self.save("running")
            try:
                optimizer = self.output / "optimizer"
                self.step("initialize", OPTIMIZER,
                    ["initialize", "--registration", self.path, "--output", optimizer],
                    interpreter="ax", outputs=[optimizer / "initialization.json"], watchdog=300)
                states = [optimizer / task / "state.json" for task in retained.TASKS]
                folder = self.output / "wave_02"
                folder.mkdir(exist_ok=True)
                request = folder / "requests.json"
                self.step("ask-02", OPTIMIZER,
                    ["ask", "--states", *states, "--count", 3, "--output", request],
                    interpreter="ax", outputs=[request], watchdog=900)
                requested = read(request)
                points = [(task, p) for task, group in requested.get("tasks", {}).items()
                          for p in group.get("candidates", [])]
                if not points:
                    self.save("finite_block_complete", stop_reason="no_registered_actual_request",
                              last_requests=bind(request))
                    return 0
                if len(points) > 6 or any(sum(t == task for t, _ in points) > 3 for task in retained.TASKS):
                    raise ValueError("The six remaining aggregate physical slots cannot expand")
                if not self.state["waves"]:
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
                    self.state["waves"].append(dict(wave=2, run_id="goal37-recurrence-" + stamp,
                                                   requests=bind(request)))
                    self.save(stage="prepare-wave-02")
                wave = self.state["waves"][0]
                native = WORK / "kaggle_parallel_vision" / wave["run_id"]
                prep = native / "preparation.json"
                self.step("prepare-02", BUILDER,
                    ["--requests", request, "--registration", self.path, "--run-id", wave["run_id"]],
                    interpreter="numerical", outputs=[prep], watchdog=1800)
                proof = native / "secondary_offline_input_review_01.json"
                self.step("input-review-02", "review_goal37_recurrence_preparation",
                    ["--preparation", prep, "--output", proof], interpreter="numerical",
                    outputs=[proof], watchdog=900)
                self.publish_portal(preparation=prep)
                bank = native / "verified_01/comparison.json"
                self.step("native-02", "run_goal37_recurrence_native",
                    ["--preparation", prep, "--execute"], outputs=[bank], watchdog=25 * 3600)
                wave.update(preparation=bind(prep), native_bank=bind(bank))
                self.save(stage="score-wave-02")
                with ThreadPoolExecutor(max_workers=2) as pool:
                    rows = list(pool.map(lambda item: self.score_one(2, bank, *item), points))
                measured = folder / "reviewed_measurements.json"
                payload = dict(schema="goal37_recurrence_actual_measurements_v1", status="verified",
                    registration=bind(self.path), requests=bind(request), native_bank=bind(bank),
                    measurements=rows, score_is_surrogate_prediction=False, held_human_outcomes_read=False)
                if measured.exists():
                    if read(measured) != payload:
                        raise ValueError("Preserve mismatching reviewed measurements")
                else:
                    write_json(measured, payload)
                for task, state in zip(retained.TASKS, states):
                    if any(r["task"] == task for r in rows):
                        receipt = folder / (task + "_tell.json")
                        self.step("tell-02-" + task, OPTIMIZER,
                            ["tell", "--state", state, "--measurements", measured, "--output", receipt],
                            interpreter="ax", outputs=[receipt], watchdog=300)
                wave["measurements"] = bind(measured)
                self.state["measurements"] = rows
                self.save("finite_block_complete", stop_reason="one_registered_continuation_measured_and_reviewed",
                    new_native_point_reviews=len(rows), new_native_objective_observations=sum(
                        read(retained.checked(r["measurement"])).get("objective") is not None for r in rows))
                return 0
            except Exception as exc:
                self.save("needs_cause_review", error=safe_message(exc))
                return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    loop = FeasibilityLoop(args.registration, args.output)
    if args.status:
        print(loop.state_path.read_text(encoding="utf-8") if loop.state_path.exists() else '{"status":"not_started"}')
    else:
        raise SystemExit(loop.run())


if __name__ == "__main__":
    main()
