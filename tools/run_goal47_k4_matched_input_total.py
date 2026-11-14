"""Run the fixed-W0 input-total control using the frozen learned connector."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from behavioral.research.joint_conv3_wang_native import validate_rates
from tools import review_goal47_k4_connector_pilot as pilot
from tools import build_joint_conv3_wang_native as builder
from tools import audit_goal47_k4_connector_input_budget as attribution
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now, state_lock


pre, review = attribution.pre, pilot.review
OUT = pilot.OUT
OUTPUT = OUT / "k4_matched_input_total_01"
REGISTRATION = OUTPUT / "registration.json"
CHOICE = OUTPUT / "actual_choice_score.json"
DIGEST = "eb502a7b6efa4e38bf077cf886edfe55156ac0a6b1b091042b11c672561940e4"
FRACTION = .65


def corrected_rates(reference, original):
    """Move all four rates by the same signed shift on each physical bin."""
    shift = (reference.sum(axis=-1) - original.sum(axis=-1)) / reference.shape[-1]
    corrected = original + shift[..., None]
    np.testing.assert_allclose(corrected.sum(axis=-1), reference.sum(axis=-1), atol=1e-10, rtol=0.)
    gaps = lambda x: x[..., :, None] - x[..., None, :]
    np.testing.assert_allclose(gaps(corrected), gaps(original), atol=1e-10, rtol=0.)
    np.testing.assert_array_equal(corrected[reference.sum(axis=-1) == 0.], 0.)
    return corrected


def plan_and_rates():
    old_audit = dict(path=str(attribution.DESTINATION), sha256=DIGEST)
    evidence = pre.read(pre.checked(old_audit))
    old_score = pre.read(pre.checked(evidence["native_score"]))
    report = old_score["review"]
    old_bank = pre.read(pre.checked(report["bank"]))
    original_preparation = pre.read(pre.checked(old_score["preparation"]))
    panel_ref = original_preparation["panel"]
    panel = pre.read(pre.checked(panel_ref))
    part = panel["tasks"]["4class"]
    connector_ref = original_preparation["rate_package"]
    connector = pre.read(pre.checked(connector_ref))
    pre.require(report["native_data_paths"] == 120 and not report["qualifies_for_disjoint_R3"]
                and old_bank["phase"] == "screen" and old_bank["task"] == "4class"
                and not old_bank["changed_Wang_parameters"]
                and connector_ref == dict(path=str(pilot.CONNECTOR), sha256=pilot.CONNECTOR_SHA)
                and connector["selected"]["fraction"] == original_preparation["direct_fraction"] == FRACTION
                and evidence["by_transition"]["unique_to_timeout"]["decreased"] == 11,
                "Require the measured loss of total drive for this exact connector")
    with np.load(pre.checked(connector["rates"]), allow_pickle=False) as raw:
        ids = raw["index"]
        baseline = raw["reference_hz"]
        old = (1.-FRACTION) * baseline + FRACTION * raw["direct_hz"]
        corrected = corrected_rates(baseline, old)
        rates = dict(index=ids, tick_edges=raw["tick_edges"], reference_hz=baseline, direct_hz=corrected)
    validate_rates(rates, np.sort(np.asarray(part["screen_indices"] + part["confirm_indices"])), 4)
    screen = np.isin(ids, part["screen_indices"])
    with np.load(pre.checked(original_preparation["portable_rates"]), allow_pickle=False) as original:
        np.testing.assert_array_equal(ids[screen], original["index"])
        np.testing.assert_array_equal(baseline[screen], original["reference_hz"])
        np.testing.assert_array_equal(old[screen], original["direct_hz"])
    pre.require(screen.sum() == (~screen).sum() == 120, "Require both disjoint source panels")
    plan = dict(
        schema="goal47_K4_fixed_W0_matched_input_total_control_v1",
        source=pre.bind(__file__), rejected_control=old_audit, original_connector=connector_ref,
        original_native_score=evidence["native_score"], original_screen_preparation=old_score["preparation"],
        panel=panel_ref, circuit="protected W0", readout="fixed 20 Hz causal 50 ms, 50 ms dwell",
        fraction_inside_combination=FRACTION,
        formula="m = 0.35*r + 0.65*d; y = m + (sum(r) - sum(m))/4 for every 30-bin rate vector",
        scope="Physical control with reference total in each image bin. The totals are allowed to differ "
              "across images, noises and time. Retain pairwise sensory differences of the frozen 65% mixture. "
              "No clipping, target-based rate changes, optimization, observer change or model promotion.",
        hypothesis="Restoring the original physical sum might restore decisions lost with lower drive "
                   "and let the same candidate's relative input reach competition. Require actual rival choices "
                   "and original response guards on the balanced TRAIN screen before a disjoint confirmation.",
        screen=120, reserved_disjoint_images=120, repeats_on_screen=1,
        max_hz=float(corrected.max()), min_hz=float(corrected.min()),
        fixed_per_bin_total=True, class_difference_preserved=True, zero_stays_zero=True,
        fitted_parameters=0, held_outcomes_read=False, human_records_in_package=False)
    return plan, rates


def prepare(account, stamp):
    plan, rates = plan_and_rates()
    OUTPUT.mkdir(parents=False, exist_ok=False)
    path = OUTPUT / "rates.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **rates)
    lock = save_new(REGISTRATION, plan | dict(status="registered_before_native_run", rates=pre.bind(path),
                                             recorded_at=now()))
    connector = save_new(OUTPUT / "connector.json", dict(
        schema="joint_conv3_connector_v1", status="connector_inputs_verified", task="4class",
        panel=plan["panel"], source=plan["source"], registration=lock, rates=pre.bind(path),
        parent_connector=plan["original_connector"], transform=plan["formula"]))
    panel = Path(plan["panel"]["path"])
    prepared = builder.build(panel, Path(connector["path"]), "4class", account, stamp, "w0")
    job, = pre.read(pre.checked(pre.read(pre.checked(prepared))["jobs_manifest"]))["jobs"]
    parent = pre.read(pre.checked(plan["original_screen_preparation"]))
    original, = pre.read(pre.checked(parent["jobs_manifest"]))["jobs"]
    fields = ("changed_parameters", "decision_readout", "native_seed", "expected_checkpoint_sha256",
              "required_docker_image", "required_nvcc_version")
    pre.require(all(job[name] == original[name] for name in fields), "Reference circuit and runtime must match")
    pre.require(all((a["index"], a["items"]) == (b["index"], b["items"])
                    for a, b in zip(job["native_plan"]["batches"], original["native_plan"]["batches"], strict=True)),
                "Physical seeds, slots, controls or image coverage differ from the completed screen")
    print(save_new(OUTPUT / "preparation.json", dict(registration=lock, connector=connector, preparation=prepared,
        jobs_manifest=pre.read(pre.checked(prepared))["jobs_manifest"], account=account, ref=job["kernel_slug"],
        status="prepared_not_submitted", held_outcomes_read=False, recorded_at=now())))


def follow(execution):
    execution = execution.resolve(strict=True)
    link = pre.read(OUTPUT / "preparation.json")
    plan = pre.read(pre.checked(link["registration"]))
    registered = pre.read(execution)
    entry, = [r for wave in registered["waves"] for r in wave["jobs"]]
    pre.require(entry["preparation"] == link["preparation"] and entry["manifest"] == link["jobs_manifest"],
                "Only the single registered physical-total control can be reviewed")
    with state_lock(OUTPUT / "choice_review_active"):
        pre.require(not CHOICE.exists(), "An exact native score already exists")
        print("Following the exact worker's existing preservation controller", flush=True)
        pilot.await_verified_output(entry)
        report = review.score(entry, plan["panel"])
        print(save_new(CHOICE, dict(
            status=report["status"], design=link["registration"], execution=pre.bind(execution), review=report,
            native_screen_qualifies=report.get("qualifies_for_disjoint_R3", False),
            no_fit_accepted=True, held_outcomes_read=False, recorded_at=now())))


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    p = modes.add_parser("prepare")
    p.add_argument("--account", choices=builder.ACCOUNTS, required=True)
    p.add_argument("--stamp", required=True)
    modes.add_parser("follow").add_argument("--execution", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.account, args.stamp)
    else:
        follow(args.execution)


if __name__ == "__main__":
    main()
