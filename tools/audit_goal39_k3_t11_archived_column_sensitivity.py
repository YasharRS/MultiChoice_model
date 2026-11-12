"""Pair actual K3 t11 input-column perturbations on human ownTRAIN choice components."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal38_k3_t11_archived_repeat_disagreement as neutral
import numpy as np

from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.class_column_plan import DATA_PHASE, NATIVE_SEED
from behavioral.research.class_column_transfer import multipliers
from bridge.class_column_capsule import HEAD_SHA256, TRAIN_SIGNATURE, parent_circuit
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_k3_t11_archived_column_sensitivity_v1"
PRIOR = probe.WORK / "pooled_human_fit_20261111_v38/K3_t11_archived_repeat_disagreement_01.json"
BANK = probe.WORK / ("kaggle_parallel_vision/goal35-class-column-20261105t113200z/"
                     "verified_native_20261106_01/comparison.json")
BANK_SHA = "2757e10590d9304dae4a76f6e3f0d06b14549a0ea14d549ed6ad57282716b7bf"
LOG_STEP = np.log(1.05)
POINTS = dict(center=(0., 0.), cow_plus_horse_minus=(LOG_STEP, 0.),
              cow_minus_horse_plus=(-LOG_STEP, 0.), dog_plus_horse_minus=(0., LOG_STEP),
              dog_minus_horse_plus=(0., -LOG_STEP))
REPS = 2000
ALPHA = .05 / 4
PSEUDO = .5
OUTCOMES = ("cow", "dog", "horse", "tie", "timeout")


def check_bank(bank):
    require(bank["schema"] == "verified_K3_class_column_pilot_repeat_shards_native_bank_v35"
            and bank["status"] == "verified" and not bank["held_human_outcomes_read"]
            and bank["native_data_paths"] == 2250 and bank["native_repeats_per_image_per_point"] == 3
            and bank["original_source0_ownTRAIN_signature"] == TRAIN_SIGNATURE,
            "Expected original verified paired K3 native pilot")
    candidates = {row["point_name"]: row for row in bank["candidates"]}
    require(len(candidates) == len(bank["candidates"]) == 5 and set(candidates) == set(POINTS),
            "Measured native points changed")
    for name, row in candidates.items():
        require(row["parameters"] == dict(zip(("u_cow", "u_dog"), POINTS[name], strict=True))
                and row["candidate"]["circuit"] == parent_circuit() and row["readout_eligible"] is True
                and row["native_paths"] == 450 and row["context"] == "source_0",
                "Original protected circuit or input perturbation changed")
    return candidates


def register(output):
    archive = bind(BANK)
    require(archive["sha256"] == BANK_SHA, "Archived comparison changed")
    bank = read(BANK)
    candidates = check_bank(bank)
    previous = read(PRIOR)
    require(previous["status"] == "verified_archived_R3_diagnostic"
            and previous["exact_same_physical_identity"] is True and not previous["held_outcomes_read"],
            "Independent native center proof required")
    from tools import goal39_k3_archive as protected
    original = protected.protected.load_plan(protected.REGISTRATION, protected.REGISTRATION_SHA256)
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_column_sensitivity_scores", source=bind(__file__),
        archive=archive, neutral_proof=bind(PRIOR), neutral_registration=previous["registration"],
        original_t11_endpoint=original["inputs"]["t11_endpoints"],
        technical_repair="The first lock rejected a bound historical main-tree manifest under the isolated "
                         "worktree. Reuse its existing sealed neutral replay and check the main manifest by "
                         "hash and explicit path containment. The second lock identified historical "
                         "downloaded-status entries. The same path, byte and SHA verifier now reads those "
                         "entries as already allowed by the project's artifact-inventory verifier. No pilot "
                         "result was scored before either repair.",
        endpoints={name: dict(path=row["endpoint_path"], sha256=row["endpoint_sha256"])
                   for name, row in candidates.items()},
        task="3class", protected_head_sha256=HEAD_SHA256, original_source_0_ownTRAIN_only=True,
        scope="150 registered images from 30 ownTRAIN sources, 450 actual native paths per arm, one common seed "
              "and three verified within-image slots. Inputs are paired per image and repeat. Only the four "
              "previously measured class-shared column directions differ; t11 dynamics and readout remain fixed.",
        difficulty="Per-image squared error of native correct-choice rate. Tie/timeout count as errors.",
        wrong_alternative="Conditional Brier averaged by original human wrong count. Condition on a substantive "
                          "wrong choice; use 0.5 pseudo-count per alternative on each native and class/noise "
                          "control estimate, including when no wrong choice occurred. No artificial native choice.",
        controls="Neutral exact t11 center and other-inner-source class/noise human TRAIN targets. "
                 "Full choice metrics also report a separate noise-only control pooled across classes.",
        uncertainty="Paired source-cluster percentile bootstrap, stratified by true class and preserving all "
                    "five noise levels. 2,000 draws and Bonferroni alpha .05/4 per endpoint for the four "
                    "fixed perturbations. Conditional on observed cohorts and finite native slot streams.",
        interpretation="A positive directional evidence flag requires both losses to improve with positive "
                       "adjusted lower bounds and no degradation in their original inner groups, plus favorable "
                       "actual JSD/accuracy and preserved bias, tie and timeout. This is a diagnostic, "
                       "not acceptance or an automatic runtime proposal.",
        bootstrap_draws=REPS, bootstrap_seed=0, new_native_paths=0, held_outcomes_read=False,
        recorded_at=now()))


class ColumnInventory(neutral.Inventory):
    """Use the original byte checks for both verified and downloaded historical rows."""

    def __init__(self, proof):
        super().__init__(proof)
        available = [row for row in self.info["files"] if row["backup_status"] in ("verified", "downloaded")]
        require(len(available) == len({row["name"] for row in available}),
                "Duplicate historical output artifact")
        self.files = {row["name"]: row for row in available}


def read_pairs(lock, bank, candidates, frozen):
    refs = read(checked(lock["neutral_registration"]))["input_proofs"]
    require(refs["neutral_bank"] == lock["archive"], "Neutral proof names a different archive")
    prior = read(checked(lock["neutral_proof"]))
    physical = prior["physical_equivalence"]
    require(physical["exact_R0_trajectory_matches"] == 150
            and physical["exact_all_repeat_input_program_matches"] == 450
            and physical["unique_within_image_seed_slot_streams"] == 3
            and physical["parent_typed_anchor_verified_in_all_three"],
            "Neutral center did not previously match exact protected t11")
    manifest = checked(bank["jobs_manifest"])
    allowed_root = probe.ROOT.parent / "Multichoice_model/dist/kaggle_parallel_vision"
    require(manifest.is_relative_to(allowed_root.resolve()), "Verified job manifest left its archive")
    jobs = sorted(read(manifest)["jobs"], key=lambda job: job["native_plan"]["repeat_shard"])
    inventories = [ColumnInventory(refs[f"neutral_inventory_{repeat}"]) for repeat in range(3)]
    parity = read(checked(refs["goal36_parity"]))
    center_parity, = (row for row in parity["controls"] if row["role"] == "K3 neutral center")
    require(center_parity["parent_mapping_sha256"] == HEAD_SHA256
            and center_parity["archived_bank"] == lock["archive"]
            and center_parity["archived_endpoint"] == lock["endpoints"]["center"],
            "Exact protected mapping or neutral archive differs")
    gain = center_parity["gain_hz"]
    sample = {r["index"]: r for r in jobs[0]["native_plan"]["pilot_selection"]["rows"]}
    member = read(checked(bank["ownTRAIN_membership"]))
    fold = read(checked(refs["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    require(member["TRAIN_signature"] == fold["train_signature"] == TRAIN_SIGNATURE
            and set(sample) == set(member["pilot_image_indices"])
            and {r["source_id"] for r in sample.values()} <= set(fold["train_ids"])
            and not {r["source_id"] for r in sample.values()} & set(fold["validation_ids"]),
            "Expected exact original pilot with no held images")
    require(len(jobs) == 3 and all(
        job["kernel_slug"] == inventory.info["ref"]
        and job["native_plan"]["repeat_shard"] == repeat
        and job["decision_readout"] == neutral.bound.archive.POLICY
        and job["native_plan"]["neural_seed"] == NATIVE_SEED
        and job["native_plan"]["pilot_selection"] == jobs[0]["native_plan"]["pilot_selection"]
        for repeat, (job, inventory) in enumerate(zip(jobs, inventories, strict=True))),
        "Exact v1 repeats or frozen readout changed")
    t11_choice = {}
    with checked(lock["original_t11_endpoint"]).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] in sample and row["repeat"] == 0:
                require(row["index"] not in t11_choice
                        and row["setting"]["mapping_sha256"] == HEAD_SHA256
                        and row["native_seed"] == NATIVE_SEED, "Exact original t11 row changed")
                t11_choice[row["index"]] = row
    require(set(t11_choice) == set(sample), "Original t11 R0 support missing")
    planned_paths = {}
    archived = defaultdict(list)
    ids = {int(index): pos for pos, index in enumerate(frozen["ids"])}
    for name, reference in lock["endpoints"].items():
        candidate = candidates[name]
        require(set(candidate["image_indices"]) == set(sample), "Image support differs")
        require(reference == dict(path=candidate["endpoint_path"], sha256=candidate["endpoint_sha256"]),
                "Locked point artifact differs")
        with checked(reference).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = name, row["repeat"], row["index"]
                require(key not in planned_paths and row["repeat"] in (0, 1, 2)
                        and row["index"] in sample and row["setting"] == candidate["candidate"]
                        and row["phase"] == DATA_PHASE, "Duplicated, unknown or non-data path")
                planned_paths[key] = row
                archived[row["repeat"], row["batch"]].append((name, row))
    require(len(planned_paths) == 2250, "Expected exactly 2,250 paired point trajectories")
    responses = {}
    seen_physical = set()
    for (repeat, batch), members in sorted(archived.items()):
        job, inventory = jobs[repeat], inventories[repeat]
        planned = job["native_plan"]["batches"][batch]
        meta, raw, selected = inventory.batch(batch)
        require(planned["phase"] == meta["phase"] == DATA_PHASE
                and planned["setting"] == meta["setting"] and float(raw["gain_hz"]) == gain,
                "Unregistered archived point setting")
        for name, row in members:
            index, slot = row["index"], row["slot"]
            key = name, repeat, index
            identity = dict(ref=inventory.info["ref"], version=1, batch=batch, slot=slot, seed=NATIVE_SEED)
            path = tuple(identity.values())
            original = planned_paths["center", repeat, index]
            require_row_policy(row, job["decision_readout"])
            require(path not in seen_physical and row["physical_native_path"] == identity
                    and row["native_seed"] == original["native_seed"] == NATIVE_SEED
                    and slot == row["expected_slot"] == original["slot"] == original["expected_slot"]
                    and planned["setting"] == row["setting"],
                    "Point and neutral do not share the original image substream")
            for field in ("index", "source_id", "label", "noise_level", "repeat", "expected_slot"):
                require(row[field] == planned["items"][slot][field] == meta["items"][slot][field],
                        "Physical batch path changed " + field)
            for field in ("source_id", "label", "noise_level"):
                require(row[field] == sample[index][field], "Paired image metadata changed " + field)
            base = frozen["rates"][ids[index]]
            weights = multipliers(candidates[name]["parameters"])
            np.testing.assert_allclose(raw["input_evidence"][slot] * gain, base * weights,
                                       atol=2e-13, rtol=2e-15)
            np.testing.assert_allclose(row["input_mean_hz"], frozen["lengths"] @ (base * weights),
                                       atol=1e-9, rtol=1e-11)
            outcome, _ = neutral.raw_choice(raw, selected, slot, row)
            if name == "center":
                baseline = t11_choice[index]
                require(slot == (baseline["slot"] + repeat) % 20, "Archived neutral slot rotation differs")
                if repeat == 0:
                    require(all(row[k] == baseline[k] for k in ("choice", "tie", "timeout", "L_s", "gap_hz")),
                            "Protected original t11 endpoint did not reproduce")
            seen_physical.add(path)
            responses[key] = outcome
    require(len(responses) == len(seen_physical) == bank["native_data_paths"],
            "Incomplete nonduplicated physical path set")
    return sample, responses, dict(physical, all_column_rates_reproduced=True,
        all_column_native_endpoints_replayed=True, newly_checked_point_paths=len(responses),
        exact_repeats_paired_by_image_seed_slot=True, full_input_archive_bound=lock["archive"],
        all_original_t11_R0_selected_endpoints_rematched=True)


def control_counts(frozen, positions, include_class):
    target = frozen["full"] / frozen["full"].sum(1, keepdims=True)
    prior = np.zeros((len(positions), 3))
    for i, pos in enumerate(positions):
        mask = (frozen["inner"] != frozen["inner"][pos]) & (frozen["noise"] == frozen["noise"][pos])
        if include_class:
            mask &= frozen["labels"] == frozen["labels"][pos]
        require(mask.any(), "Empty original inner TRAIN comparator")
        prior[i] = target[mask].mean(0)
    return prior


def loss_components(native, human, labels, *, smooth):
    truth = np.eye(3, dtype=bool)[labels]
    human_correct = (human * truth).sum(1)
    native_correct = (native * truth).sum(1)
    difficulty = (native_correct - human_correct) ** 2
    human_wrong = np.where(truth, 0., human)
    native_wrong = np.where(truth, 0., native + smooth)
    weight = human_wrong.sum(1)
    h = np.divide(human_wrong, weight[:, None], out=np.zeros_like(human_wrong), where=weight[:, None] > 0)
    q = native_wrong / native_wrong.sum(1, keepdims=True)
    conditional = weight * np.square(q - h).sum(1)
    return np.stack((difficulty, conditional), axis=1), np.stack((np.ones(len(labels)), weight), axis=1)


def grouped_native(human, native, labels, noise, limits):
    values = []
    bias = np.abs(native[:, :3].mean(0)-human.mean(0)).max()
    for level in neutral.LEVELS:
        for label in range(3):
            selected = (noise == level) & (labels == label)
            a, b = np.pad(human[selected].mean(0), (0, 2)), native[selected].mean(0)
            values.append((neutral.bound.archive.jsd(a.tolist(), b.tolist()), abs(a[label]-b[label])))
    jsd, accuracy = np.mean(values, axis=0)
    return dict(choice_jsd=float(jsd), accuracy_mae=float(accuracy), max_response_bias=float(bias),
                ties=float(native[:, 3].mean()), timeouts=float(native[:, 4].mean()),
                within_original_JSD_margin=bool(jsd <= limits["choice_jsd"]),
                within_original_accuracy_margin=bool(accuracy <= limits["accuracy"]))


def analyze(sample, responses, frozen, margins):
    order = sorted(sample)
    labels = np.array([sample[i]["label"] for i in order])
    sources = np.array([sample[i]["source_id"] for i in order])
    levels = np.array([sample[i]["noise_level"] for i in order])
    loc = {int(index): pos for pos, index in enumerate(frozen["ids"])}
    positions = np.array([loc[i] for i in order])
    folds = frozen["inner"][positions]
    require(np.array_equal(labels, frozen["labels"][positions])
            and np.array_equal(levels, frozen["noise"][positions])
            and np.array_equal(sources, frozen["sources"][positions]),
            "Physical and human ownTRAIN index do not align")
    human = frozen["full"][positions]
    human /= human.sum(1, keepdims=True)
    np.testing.assert_allclose(human*20., np.rint(human*20.), atol=1e-10, rtol=0.)
    require(Counter(zip(labels, levels)) == Counter({(i,l):10 for i in range(3) for l in neutral.LEVELS}),
            "Original sample is not balanced across all 15 cells")
    rng = np.random.default_rng(0)
    groups = []
    for label in range(3):
        sources_in_class = sorted(set(sources[labels == label]))
        rows = np.stack([np.flatnonzero(sources == s) for s in sources_in_class])
        require(rows.shape == (10, 5), "Every bootstrap source requires all five noise levels")
        groups.append(rows[rng.integers(0, len(rows), size=(REPS, len(rows)))].reshape(REPS, -1))
    bootstrap = np.concatenate(groups, axis=1)
    require(set(folds) == {0, 1, 2}, "Original inner folds must be represented")

    probabilities = {}
    losses = {}
    responses_table = {}
    for name in POINTS:
        table = np.array([[responses[name, r, i] for r in range(3)] for i in order])
        native = np.eye(5)[table].mean(1)
        responses_table[name] = table
        probabilities[name] = native
        losses[name], weights = loss_components(native[:, :3], human, labels, smooth=PSEUDO/3.)
    no_image = control_counts(frozen, positions, False)
    class_noise = control_counts(frozen, positions, True)
    losses["class_noise"], _ = loss_components(class_noise, human, labels, smooth=PSEUDO/20.)
    metrics = {name: grouped_native(human, values, labels, levels, margins)
               for name, values in {**probabilities, "no_image": np.pad(no_image, ((0, 0), (0, 2)))}.items()}
    center = losses["center"]
    outcome = {}
    for name, rows in losses.items():
        improvement = center-rows
        pooled = rows.sum(0) / weights.sum(0)
        effects = improvement.sum(0) / weights.sum(0)
        bootstrap_effect = improvement[bootstrap].sum(1) / weights[bootstrap].sum(1)
        interval = np.quantile(bootstrap_effect, [ALPHA/2, 1-ALPHA/2], axis=0).T
        subgroups = {}
        for key, strata in (("inner_fold", folds), ("label", labels), ("noise", levels)):
            subgroups[key] = []
            for group in np.unique(strata):
                mask = strata == group
                group_weights = weights[mask].sum(0)
                require(np.all(group_weights > 0), "No target wrong responses in a diagnostic subgroup")
                gains = improvement[mask].sum(0) / group_weights
                subgroups[key].append(dict(group=float(group) if key=="noise" else int(group),
                                           images=int(mask.sum()), gains=gains.tolist()))
        flag = False
        transitions = None
        if name in POINTS:
            old, new = responses_table["center"], responses_table[name]
            changed = old != new
            switched = np.bincount((old*5+new).ravel(), minlength=25).reshape(5, 5)
            transitions = dict(actual_changed_paths=int(changed.sum()),
                original_to_candidate=switched.tolist(),
                images_with_at_least_one_changed_path=int(changed.any(1).sum()),
                paths_with_wrong_to_other_wrong=int(((old < 3) & (new < 3) & changed
                    & (old != labels[:, None]) & (new != labels[:, None])).sum()))
            scored = metrics[name]
            reference = metrics["center"]
            simple = metrics["no_image"]
            flag = bool(np.all(effects > 0) and np.all(interval[:,0] > 0)
                        and all(min(row["gains"]) >= 0 for row in subgroups["inner_fold"])
                        and all(scored[k] < min(reference[k], simple[k]) for k in ("choice_jsd", "accuracy_mae"))
                        and all(scored[k] <= reference[k]+1e-12
                                for k in ("max_response_bias", "ties", "timeouts")))
        outcome[name] = dict(loss=pooled.tolist(), gain_versus_protected_center=effects.tolist(),
            source_cluster_interval=interval.tolist(), original_subgroups=subgroups, transitions=transitions,
            supports_further_native_qualification=flag)
    return dict(component_order=["difficulty_Brier", "conditional_wrong_alternative_Brier"],
                transition_state_order=list(OUTCOMES), measured_points=outcome,
                native_choice_guards=metrics, sources=30, images=150, human_rows=3000,
                qualified_directions=[n for n,x in outcome.items() if x["supports_further_native_qualification"]])


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["source"] == bind(__file__)
            and lock["status"] == "locked_before_column_sensitivity_scores" and lock["schema"] == SCHEMA,
            "Exact prospective lock required")
    archive = read(checked(lock["archive"]))
    candidates = check_bank(archive)
    prior = read(checked(lock["neutral_proof"]))
    plan = read(checked(lock["neutral_registration"]))
    require(prior["registration"] == lock["neutral_registration"] and plan["source_0_held_allowed"] is False,
            "Original TRAIN boundary changed")
    start = process_time()
    with reserve(probe.WORK/"cpu_fit_slots", timeout=30):
        from tools import goal39_k3_archive as protected
        frozen = protected.protected.load_inputs(
            protected.protected.load_plan(protected.REGISTRATION, protected.REGISTRATION_SHA256))
        sample, outcomes, physical = read_pairs(lock, archive, candidates, frozen)
        result = analyze(sample, outcomes, frozen, plan["original_margins"])
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_archived_column_sensitivity_complete",
        registration=bind(registration), physical=physical, analysis=result,
        actual_archived_paths=2250, held_outcomes_read=False, new_native_paths=0, model_promoted=False,
        process_seconds=process_time()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    score = sub.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for action in (lock, score):
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else
          run(args.registration, args.sha256, args.output))
