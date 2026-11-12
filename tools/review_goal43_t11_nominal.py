"""Independently compare paired t11 nominal trajectories and original readout."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from behavioral.research import accumulated_readout as accumulated
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from tools import validate_goal43_t11_nominal as nominal
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


EXPOSURE_MS = 250
NOMINAL_LOCK = "9febe405862c7e5f623e7ea747de9597b0e8588232b82cda37960c167c00c804"


def analysis_plan():
    prior = nominal.fixed(nominal.OUT/"t11_nominal_registration_02.json", NOMINAL_LOCK)
    return dict(schema="goal43_t11_nominal_review_plan_v1", prior=prior,
                source=bind(__file__), accumulated_source=bind(accumulated.__file__),
                exposure_ms=EXPOSURE_MS, dwell_ms=50, step_ms=5, cutoff_ms=1000,
                primary="Unmodified common native readout and separate fixed-count mechanistic comparison.",
                separate_system_level="Reuse the Goal38 accumulation rule once, with the same fixed exposure and no "
                                      "threshold search. Derive each arm's boundary from its own 20 blanks, then test the "
                                      "same weak preferred controls. This cannot override the common native-policy gate.",
                human_outcomes_allowed=False)


def review(on_path, off_path, analysis_path, output):
    analysis_ref = bind(analysis_path)
    analysis = read(nominal.checked(analysis_ref))
    nominal.require({k:v for k,v in analysis.items() if k != "recorded_at"} == analysis_plan(),
                    "Prospective nominal review lock differs")
    refs = {"ON": bind(on_path), "OFF": bind(off_path)}
    inputs = {arm:read(nominal.checked(ref)) for arm,ref in refs.items()}
    on, off = inputs["ON"], inputs["OFF"]
    nominal.require(on["registration"] == off["registration"] == analysis["prior"],
                    "Nominal arms have different registered designs")
    lock = read(nominal.checked(on["registration"]))
    nominal.require(lock["schema"] == nominal.SCHEMA and lock["common_readout"] == nominal.POLICY,
                    "Wrong common readout")
    for arm,value in inputs.items():
        nominal.require(value["arm"] == arm and value["status"] == "completed"
                        and not value["human_rows_opened"] and not value["held_outcomes_opened"]
                        and value["new_image_paths"] == 0, "Complete image-free nominal controls required")

    summarized, accumulation = {}, {}
    for name,case in lock["controls"].items():
        sides = {arm: value["reports"][name] for arm,value in inputs.items()}
        proof = sides["ON"]["pair_proof"]
        nominal.require(proof == sides["OFF"]["pair_proof"] and proof["hash_covered_ticks"] == 30000
                        and set(proof["streams"]) == set(nominal.STREAMS)
                        and min(proof["event_counts"][s] for s in ("background_e","background_i")) > 0
                        and (proof["event_counts"]["stimulus_e"] > 0) == (name == "rotating_control"),
                        "Exact paired exogenous input events and initial voltage required")
        values = {}
        accumulation[name] = {}
        for arm, side in {**sides,"archived_CUDA_ON":dict(raw=case["files"]["activity.npz"])}.items():
            with np.load(nominal.checked(side["raw"]),allow_pickle=False) as raw:
                clock, counts = raw["time_ms"], raw["pool_counts"]
            np.testing.assert_allclose(clock,np.arange(30000)*.1,rtol=0.,atol=1e-8)
            nominal.require(counts.shape == (20,3,30000) and counts.dtype.kind in "iu"
                            and counts.max() <= 240 and counts.min() >= 0, "Invalid population counts")
            step = np.arange(1,30001)
            c = np.pad(counts.cumsum(axis=2,dtype=np.int64),((0,0),(0,0),(1,0)))
            hz = (c[:,:,step]-c[:,:,np.maximum(0,step-500)])/12.
            original = apply_policy(hz,clock,nominal.POLICY,window_ms=1000.)
            fixed = []
            for row in counts:
                totals = [int(x.sum()) for x in row[:,500:10501]]
                strongest = max(totals)
                fixed.append(-1 if strongest == 0 else -2 if totals.count(strongest) > 1 else totals.index(strongest))
            reported = nominal.decode(counts,clock,case["items"],name)
            np.testing.assert_array_equal(reported["native_choices"], original["choice"])
            np.testing.assert_array_equal(reported["fixed_count_choices"], fixed)
            nominal.require(arm == "archived_CUDA_ON" or reported == side["result"],
                            "Independent paired-count replay disagrees")
            values[arm] = reported
            accumulation[name][arm] = accumulated.accumulate(counts, clock)
        summarized[name] = dict(arms=values, pair_proof=proof,
                                fixed_count_changed=int(np.count_nonzero(np.array(values["ON"]["fixed_count_choices"])
                                                                         != values["OFF"]["fixed_count_choices"])))
    archive_pass = all(v["arms"]["archived_CUDA_ON"]["passes"] for v in summarized.values())
    eligibility = {arm:all(v["arms"][arm]["passes"] for v in summarized.values()) for arm in refs}
    separate = {}
    for arm in refs:
        background, rotated = [accumulation[name][arm] for name in ("background_control","rotating_control")]
        bound = accumulated.background_boundary(background, EXPOSURE_MS)
        blank_decisions = accumulated.decide(background, EXPOSURE_MS, bound)
        rotate_decisions = accumulated.decide(rotated, EXPOSURE_MS, bound)
        unique_blank = int(np.sum(blank_decisions[:,0] >= 0))
        preference = preferred_response(lock["controls"]["rotating_control"]["items"],rotate_decisions[:,0],3)
        nominal.require(unique_blank <= 1, "Accumulated blank boundary replay differs")
        separate[arm] = dict(boundary=bound, blank_unique=unique_blank, preferred=preference,
                             rotating_choices=rotate_decisions[:,0].astype(int).tolist())
    nominal.require(archive_pass, "Original archived K3 GPU ON must pass both nominal controls")
    return nominal.fixture.save_new(nominal.output_path(output),dict(
        schema="goal43_exact_t11_nominal_recurrence_independent_review_v1",
        status="verified_paired_nominal_controls", registration=on["registration"], analysis_registration=analysis_ref,
        arm_reports=refs, source=bind(__file__),
        cases=summarized, original_CUDA_ON_passes=archive_pass, common_native_policy_eligible=eligibility,
        qualifies_for_native_anchor_preparation=all(eligibility.values()), actual_new_nominal_trials=80,
        separate_label_free_accumulated_policy=separate,
        exact_CUDA_anchor_replayed_now=False, held_outcomes_opened=False, human_rows_opened=False,
        image_trajectories_created=0, human_fit_accepted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register","review"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", type=Path, required=True)
        if command == "review":
            for name in ("on","off","analysis"):
                sub.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "register":
        print(nominal.fixture.save_new(nominal.output_path(args.output),dict(**analysis_plan(),recorded_at=now())))
    else:
        print(review(args.on,args.off,args.analysis,args.output))
