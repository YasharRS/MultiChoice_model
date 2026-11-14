"""Verify the fixed-W0 choice-distribution connector and score its actual screen."""
from argparse import ArgumentParser
from pathlib import Path
import time

import numpy as np

from tools import prepare_goal47_regional_rates as rates
from tools import review_goal47_joint_choice_screen as review
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now, state_lock


WORK = rates.WORK
RUNS = WORK / "conv3_wang_joint_fit_20261113_01"
CONNECTOR = RUNS / "k4_choice_distribution_01/4class_connector.json"
EXECUTION = RUNS / "execution_k4_choice_distribution.json"
BACKUP_EXECUTION = RUNS / "execution_k4_choice_distribution_second_queue.json"
OUT = WORK / "pooled_human_fit_20261113_v48"
CONNECTOR_SHA = "467e2afa136209cc7d4419345fc404c0253dc6c389bf8d6c84f6c3c105006fc2"
DISCOVERY_SALT = "joint-conv3-v1|4class|"


def verify_input(execution=EXECUTION):
    from hashlib import sha256

    connector_ref = dict(path=str(CONNECTOR), sha256=CONNECTOR_SHA)
    connector = review.read(review.checked(connector_ref))
    plan_ref = dict(path=str(rates.OUT / "panel_01.json"), sha256=rates.PANEL_SHA256)
    panel = review.read(review.checked(plan_ref))
    protocol = review.read(review.checked(panel["protocol"]))
    registration = review.read(review.checked(connector["registration"]))
    review.checked(connector["source"])
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    part = panel["tasks"]["4class"]
    fixture = review.read(review.checked(part["fixture"]))
    rows = {row["index"]: row for row in fixture["rows"]}
    screening = set(part["screen_sources"])
    confirmation = set(part["confirm_sources"])
    allowed = set(fold["train_ids"])
    review.require(not screening & confirmation and screening | confirmation <= allowed
                   and not allowed & set(fold["validation_ids"]), "Discovery or panel overlapped external evaluation")
    train = allowed - screening - confirmation
    expected_indices = [i for i in sorted(rows) if rows[i]["source_id"] in train]
    grouped = {}
    for label in range(4):
        names = {rows[i]["source_id"] for i in expected_indices if rows[i]["label"] == label}
        ordered = sorted(names, key=lambda s: sha256((DISCOVERY_SALT+s).encode()).digest())
        grouped.update({s: i%3 for i,s in enumerate(ordered)})
    review.require(connector["panel"] == registration["panel"] == plan_ref and len(train) == len(grouped) == 64
                   and registration["fit_indices"] == expected_indices
                   and registration["discovery_sources_by_fold"] == grouped
                   and len(expected_indices) == connector["discovery_images"] == 320
                   and connector["discovery_human_observations"] == 6400
                   and connector["screen_indices"] == part["screen_indices"]
                   and connector["confirm_indices"] == part["confirm_indices"]
                   and connector["human_response_targets_included"] is False
                   and connector["raw_human_records_included"] is False,
                   "The candidate must fit discovery source groups only")
    selected = connector["selected"]
    cv = selected["discovery_cv"]
    review.require(selected["fraction"] == .65 and selected["features"] == 24
                   and cv["log_loss_gain"] > 0 and all(cell["gain"] > 0 for cell in cv["focal"])
                   and all(cell["previously_correct_lost"] == 0 for cell in cv["easy"])
                   and all(x["converged"] for x in [*selected["folds"], connector["all_discovery_fit"]]),
                   "Converged source-group validation with both focal directions is required")

    journal = review.read(execution)
    row, = [entry for wave in journal["waves"] for entry in wave["jobs"]]
    prep = review.read(review.checked(row["preparation"]))
    job, = review.read(review.checked(row["manifest"]))["jobs"]
    review.require(prep["phase"] == "screen" and prep["panel"] == plan_ref and prep["rate_package"] == connector_ref
                   and prep["direct_fraction"] == .65 and prep["direct_gain"] == 1.
                   and prep["variant"] == "w0" and job["changed_parameters"] == []
                   and prep.get("binned_delivery") is None,
                   "The paired preparation must hold W0 fixed")
    from decision.synaptic_precision import SynapticCircuit

    settings = job["native_plan"]
    keys = SynapticCircuit.__dataclass_fields__
    physical = [SynapticCircuit(**{name: val for name,val in record["circuit"].items() if name in keys}).to_dict()
                for record in (settings["candidates"][0], settings["reference_candidate"])]
    review.require(physical[0] == physical[1] and physical[0] == settings["candidates"][0]["circuit"]
                   and job["new_native_image_paths"] == 120
                   and job["human_data_uploaded"] is False and job["expected_version_number"] == 1,
                   "Native physical, privacy or panel provenance changed")

    with np.load(review.checked(connector["rates"]), allow_pickle=False) as z,             np.load(review.checked(connector["events"]), allow_pickle=False) as e,             np.load(review.checked(prep["portable_rates"]), allow_pickle=False) as packed:
        indices = z["index"]
        widths = np.diff(rates.TICKS)*rates.TICK_SECONDS
        weights = e["event_weights"]
        np.testing.assert_array_equal(z["tick_edges"], rates.TICKS)
        np.testing.assert_array_equal(e["tick_edges"], rates.TICKS)
        np.testing.assert_array_equal(packed["tick_edges"], rates.TICKS)
        np.testing.assert_array_equal(indices, e["index"])
        np.testing.assert_array_equal(indices, sorted(set(part["screen_indices"]) | set(part["confirm_indices"])))
        review.require(weights.shape == (216,4) and np.isfinite(weights).all() and np.min(weights) >= 0
                       and np.all(np.any(weights>0,axis=0)), "Weight geometry or domain differs")
        expected_rates = (e["event_counts"] @ weights)/widths[None,:,None]
        np.testing.assert_allclose(z["direct_hz"], expected_rates, atol=1e-10, rtol=1e-12)
        screen = np.isin(indices, part["screen_indices"])
        np.testing.assert_array_equal(packed["index"], indices[screen])
        np.testing.assert_array_equal(packed["reference_hz"], z["reference_hz"][screen])
        baseline = z["reference_hz"]
        changed = (1-.65)*baseline + .65*z["direct_hz"]
        np.testing.assert_array_equal(packed["direct_hz"], changed[screen])
        review.require(np.isfinite(changed).all() and changed.min() >= 0 and changed.max() <= 10000,
                       "Physical rate domain failed")
        prefix = np.clip(3000-rates.TICKS[:-1], 0, np.diff(rates.TICKS))
        before, after = (np.einsum("itk,t->ik", arm[screen], prefix / prefix.sum())
                         for arm in (baseline,changed))
        labels = np.array([rows[i]["label"] for i in indices[screen]])
        noise = np.array([rows[i]["noise_level"] for i in indices[screen]])
        focal = {f"{a}_to_{b}":dict(rival_median_Hz=[float(np.median(arm[(labels==a)&(noise==.92),b]))
                                                   for arm in (before,after)])
                 for a,b in ((2,3),(3,2))}
        correct = before.argmax(axis=-1)==labels
        easy = {str(level):int(np.sum(correct & (noise==level) & (after.argmax(axis=-1)!=labels)))
                for level in (.68,.74)}
    return row, dict(schema="goal47_k4_choice_distribution_physical_review_v1", connector=connector_ref,
                     panel=plan_ref, source=review.bind(__file__), preparation=row["preparation"],
                     discovery_source_groups=len(grouped), unchanged_W0=True, screen_images=120,
                     static_weights_by_class=True, no_confirmation_or_screen_human_outcomes_read=True,
                     focal_250ms=focal, previous_easy_leaders_lost=easy, date=now())


def choice_review(row, proof):
    result = review.score(row, proof["panel"])
    return dict(status=result["status"], preparation=row["preparation"], review=result,
                criterion="Original Goal47 choice-only screen and 5% disjoint R3 criterion. "
                          "DT, RT and confidence remain separate.", date=now())


def verify_deployment(execution):
    review.require(execution in {EXECUTION, BACKUP_EXECUTION},
                   "Use one of the two registered copies of the same pilot")
    row, proof = verify_input(execution)
    if execution != EXECUTION:
        original, frozen = verify_input()
        first = review.read(review.checked(original["preparation"]))
        second = review.read(review.checked(row["preparation"]))
        jobs = [review.read(review.checked(arm["manifest"]))["jobs"][0] for arm in (original, row)]
        review.require(jobs[0]["native_plan"] == jobs[1]["native_plan"]
                       and all(first[k]["sha256"] == second[k]["sha256"] for k in ("portable_rates", "rate_package"))
                       and all(proof[k] == frozen[k] for k in
                               ("panel", "connector", "focal_250ms", "previous_easy_leaders_lost")),
                       "The alternate submission must have the same rates, controls, seeds and slots")
    return row, proof


def await_verified_output(row, *, max_wait=8 * 3600, interval=15):
    """Follow only the existing controller's local handoff for this exact submission."""
    deadline = time.monotonic() + max_wait
    while True:
        controller = review.read(row["controller"])
        review.require(controller["preparation"] == row["preparation"], "Wrong active controller")
        stage = controller["stage"]
        if stage in {"scored", "remote_failed_preserved"}:
            return
        if stage == "requires_review":
            bank = controller.get("bank")
            if bank and controller.get("exact_status") == "COMPLETE":
                # A failure in the continuous-outcome scorer must not hide
                # the independently verified categorical choices.
                review.require(review.read(review.checked(bank))["preparation"] == row["preparation"],
                               "The available native bank belongs to another run")
                return
            raise RuntimeError("Controller needs local review before native choices can be scored")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Observation window expired; inspect the same exact existing controller")
        time.sleep(min(interval, remaining))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "score", "follow"))
    parser.add_argument("--execution", type=Path, default=EXECUTION)
    args = parser.parse_args()
    execution = args.execution.resolve()
    row, proof = verify_deployment(execution)
    if args.stage == "preflight":
        print(save_new(OUT / "k4_choice_distribution_preflight_01.json", proof))
        return
    target = OUT / "k4_choice_distribution_score_01.json"
    with state_lock(OUT / "k4_native_choice_review_active"):
        if target.is_file():
            receipt = review.read(target)
            review.require(receipt["preparation"] == row["preparation"], "Existing score belongs to another pilot")
            print(review.bind(target), flush=True)
            return
        if args.stage == "follow":
            print("Waiting for the existing local controller to preserve the exact notebook outputs.", flush=True)
            await_verified_output(row)
        print(save_new(target, choice_review(row, proof) | {"execution": review.bind(execution)}), flush=True)


if __name__ == "__main__":
    main()
