"""Compare the fixed K4 sensory intervention with exact paired original TRAIN choices."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from behavioral.pilot.observation import balanced_weights, choice_matrix
from behavioral.research.paired_sensory_native_plan import check_owntrain_sources, validate_cached_baseline
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.population_gain_fit import GUARDS, metrics, objective
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.screen_nmda_charge_choices import own_rows


ROOT = Path(__file__).resolve().parents[1]
TASK = "4class"
TOL = 1e-12


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(ref):
    require(bind(ref["path"]) == ref, "Registered choice-scoring dependency changed")
    return Path(ref["path"])


def endpoints(path, index_set):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            idx = row["index"]
            if idx not in index_set or row["repeat"] != 0:
                continue
            require(idx not in result and row["task"] == TASK and row["split"] == "test_noisy",
                    "Duplicate or foreign native endpoint")
            result[idx] = row
    require(set(result) == index_set, "Incomplete archived original R0 support")
    return result


def score(bank_path, registration_path):
    bank, reg = read(bank_path), read(registration_path)
    require(bank["schema"] == "verified_goal37_k4_sensory_composition_native_R0_v1"
            and bank["status"] == "verified" and len(bank["candidates"]) == 2,
            "Independent exact-version native collection required")
    require(reg["schema"] == "goal37_k4_sensory_composition_choice_registration_v1"
            and reg["source"] == bind(__file__) and reg["scope"] == "source_0_ownTRAIN_R0",
            "Prospective original choice guard contract required")
    if not all(row["readout_eligible"] for row in bank["candidates"]):
        return dict(status="native_control_infeasible", choice_scored=False, choice_qualified=False,
                    held_outcomes_scored=False, human_fit_accepted=False, goal_complete=False)
    manifest = read(checked(bank["jobs_manifest"]))
    require(manifest["native_measurement_design"] == bank["design"]
            and sha(reg["native_registration"]["path"]) == reg["native_registration"]["sha256"]
            and manifest["registration_sha256"] == reg["native_registration"]["sha256"],
            "Archive belongs to another registered model")
    protocol_path = checked(reg["protocol"])
    protocol = read(protocol_path)
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    cohort, candidate, anchor = set(), {}, {}
    for job in manifest["jobs"]:
        plan = job["native_plan"]
        sources = set(plan["selected_source_ids"])
        require(not (cohort & sources), "Source split across shards")
        check_owntrain_sources(protocol_path, sources)
        cohort.update(sources)
        index = set(plan["coverage"]["image_indices"])
        entry, = [e for e in bank["candidates"] if e["job"] == job["job"]]
        require(entry["native_paths"] == len(index) == 100, "Incomplete data shard")
        new = endpoints(checked(entry["endpoint"]), index)
        old = validate_cached_baseline(plan, checked(reg["paired_a1p5_R0"]))
        for idx, row in new.items():
            parent = old[idx]
            require(all(row[n] == parent[n] for n in ("source_id", "label", "noise_level", "slot", "native_seed"))
                    and row["physical_native_path"]["version"] == 1 and idx not in candidate,
                    "Actual new and cached reference streams differ")
        candidate.update(new)
        anchor.update(old)
    require(len(cohort) == 40 and len(candidate) == len(anchor) == 200, "Complete paired balanced pilot required")
    protected = endpoints(checked(reg["protected_R10_endpoints"]), set(candidate))
    for idx, row in protected.items():
        require(all(row[key] == anchor[idx][key] for key in ("source_id", "label", "noise_level", "slot", "native_seed")),
                "Protected R10 repeat0 physical stream differs")
    human_path = protocol["dataset"]["trials_path"]
    require(sha(human_path) == protocol["dataset"]["trials_sha256"], "Original human observations changed")
    train = own_rows(human_path, TASK, fold)
    require(len(train) == 11200 and training_signature(train) == fold["train_signature"], "Original ownTRAIN ownership changed")
    pilot = [row for row in train if row["source_id"] in cohort]
    require(len(pilot) == 4000, "All original pilot observations required")
    groups, target = choice_matrix(pilot, 4, True, balanced_weights(pilot, True))
    control_groups, all_train = choice_matrix(train, 4, True, balanced_weights(train, True))
    require(groups == control_groups and len(groups) == 20, "Original class/noise cells differ")
    no_image = np.repeat(all_train.reshape(5, 4, 6).mean(1)[:, None, :], 4, axis=1).reshape(20, 6)
    matrices = {"noise_only": no_image}
    for name, by_index in (("composition", candidate), ("paired_a1p5_R0", anchor), ("protected_R0", protected)):
        rows = list(by_index.values())
        support, matrix = choice_matrix(rows, 4, False, balanced_weights(rows, False))
        require(support == groups, "Native arm omitted a class/noise cell")
        matrices[name] = matrix
    margins = fold["human_human_margins"]
    scores = {name: dict(**metrics(target, matrix, 4), choice_loss=objective(target, matrix, 4, margins),
                         response_matrix=matrix.tolist()) for name, matrix in matrices.items()}
    new = scores["composition"]
    guards = {ref: {key: new[key] <= scores[ref][key] + TOL for key in GUARDS}
              for ref in ("paired_a1p5_R0", "protected_R0")}
    better_choice_loss = {ref: new["choice_loss"] < scores[ref]["choice_loss"] - TOL for ref in guards}
    qualifies = all(all(guard.values()) for guard in guards.values()) and all(better_choice_loss.values())
    changed = sum((candidate[i]["choice"], candidate[i]["tie"], candidate[i]["timeout"]) !=
                  (anchor[i]["choice"], anchor[i]["tie"], anchor[i]["timeout"]) for i in candidate)
    return dict(status="verified_native_pilot_choice_screen", choice_scored=True,
                original_ownTRAIN_observations=4000, paired_native_paths_per_arm=200, changed_choice_states=changed,
                groups=groups, margins=margins, scores=scores, guards=guards, better_choice_loss=better_choice_loss,
                choice_qualified=qualifies, held_outcomes_scored=False, new_observer_fits=0,
                scope="One prospective K4 source_0 ownTRAIN R0 pilot. Every choice remains a native endpoint. "
                      "Noise-only uses original ownTRAIN. Qualification here does not authorize model promotion.",
                human_fit_accepted=False, goal_complete=False)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("bank", "registration", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(ROOT.parent / "work") and output.parent.is_dir(), "Use a new output under work")
    with state_lock(output):
        require(not output.exists(), "Keep the completed score")
        cpu = time.process_time()
        result = score(args.bank, args.registration)
        result.update(schema="goal37_k4_sensory_composition_choice_result_v1", bank=bind(args.bank),
                      registration=bind(args.registration), actual_process_seconds=time.process_time()-cpu,
                      recorded_at=datetime.now(timezone.utc).isoformat())
        write_json(output, result)
    print(json.dumps({key: result[key] for key in ("status", "choice_qualified")}))


if __name__ == "__main__":
    main()
