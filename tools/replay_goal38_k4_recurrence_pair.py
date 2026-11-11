"""Compare identical fixed-time choices on the archived K4 recurrence ON/OFF overlap."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools.compare_goal38_fixed_clock_wang import fixed_clock_features, fixed_rows
from tools.compare_goal38_sensory_reporting import save_new
from tools.fit_goal38_accumulated_wang import choice_metrics
from tools.validate_goal38_reporting_folds import WORK, checked, inputs, load_registration, new_path, partition, require
import numpy as np

from behavioral.research.pooled_observation import make_target
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import Archive, rows


SCHEMA = "goal38_fixed_clock_native_recurrence_overlap_v1"
OVERLAP_SHA = "fd9b602cf0ac2964d4b394b29ad5974c6980a7edc3bd2cdee8b694d7fd896b56"


def register(state_path, output):
    state = read(state_path)
    source = state["original_fold_registration"]
    plan = load_registration(checked(source), source["sha256"])
    overlap = WORK / "coupled_column_wang_20261106/goal36_attribution_cache_overlap_20261110_01.json"
    require(sha(overlap) == OVERLAP_SHA, "Exact independently verified recurrence overlap required")
    old = read(overlap)
    b = read(checked(old["old_off_bank"]))
    a, = [a for a in b["jobs"] if a["job"] == "wang-off-4c"]
    candidate, = [a for a in b["candidates"] if a["task"] == "4class"]
    require(a["status"] == "verified" and a["old_anchor"]["actual_spike_checks"]["passed"]
            and a["old_anchor"]["reference"]["ref"] in plan["tasks"]["4class"]["refs"]
            and a["inventory"] == old["k4_reference_off"]["inventory"]
            and candidate["recurrence_off"] and not candidate["readout_eligible"]
            and len(old["k4_reference_off"]["matched_r0_paths"]) == 75,
            "Missing genuine ON replay or exact OFF overlap")
    return save_new(new_path(output), dict(schema=SCHEMA, status="locked_before_recurrence_overlap_score", source=bind(__file__),
        original_plan=source, on_proof=state["original_fold_TRAIN_locks"]["4class"], overlap=bind(overlap),
        off_manifest=b["jobs_manifest"], off_bank=old["old_off_bank"], recorded_at=now(),
        scopes="75 paired R0 images, 15 sources with all five noises, source_0 ownTRAIN only. OFF35 had failed its original "
               "weak-drive control. A common fixed-window endpoint readout is a diagnostic and does not qualify that control.",
        rule="Hard unique leader of accumulated selective spikes at 1000ms after sensory onset in both actual circuits. "
             "Ties and silence retained. No reporting weights fitted.", human_population_generalization=False))


def load_trace(meta_path, activity_path, batch):
    metadata = read(meta_path)
    require(metadata["index"] == batch and metadata["input_window_ms"] == [50, 1050.],
            "Original input window differs")
    with np.load(activity_path, allow_pickle=False) as z:
        counts, clock = z["pool_counts"], z["time_ms"]
        rates = z["input_evidence"] * float(z["gain_hz"])
    require(counts.shape == (20, 4, 30000) and rates.shape == (20, 30, 4), "Incorrect native geometry")
    decoded = np.column_stack(fixed_clock_features(counts, clock)[1:])
    return metadata, rates, decoded


def run(registration, digest, output):
    a = read(registration)
    require(sha(registration) == digest and a["schema"] == SCHEMA and a["source"] == bind(__file__)
            and a["status"] == "locked_before_recurrence_overlap_score", "Exact locked recurrence comparison required")
    base = a["original_plan"]
    plan = load_registration(checked(base), base["sha256"])
    protocol, human, native = inputs(plan, "4class")
    old = read(checked(a["overlap"]))["k4_reference_off"]
    off_job, = [j for j in read(checked(a["off_manifest"]))["jobs"] if j["job"] == "wang-off-4c"]
    on_lock = read(checked(a["on_proof"]))
    off_archive = Archive([old["inventory"]], {off_job["kernel_slug"]: off_job}, "4class")
    original = {r["index"]: r for r in native if r["repeat"] == 0}
    off = {r["index"]: r for r in rows(old["endpoints"]) if r["repeat"] == 0}
    on_batches, off_batches, refs = {}, {}, {}
    matched, on_choices, off_choices = [], [], []
    for item in old["matched_r0_paths"]:
        i = item["index"]
        u, v = original[i], off[i]
        x, y = u["physical_native_path"], v["physical_native_path"]
        require(x["version"] == y["version"] == 1 and y["ref"] == off_job["kernel_slug"]
                and x["seed"] == y["seed"] == item["seed"] and x["slot"] == y["slot"] == item["slot"]
                and y["batch"] == item["batch"] and all(u[k] == v[k] for k in ("index", "label", "source_id", "noise_level"))
                and all(u["setting"][k] == v["setting"][k] for k in ("gain", "contrast", "window_ms", "mapping_sha256")),
                "Sensory or random-stream pairing differs")
        on_circuit, off_circuit = u["setting"]["circuit"], v["setting"]["circuit"]
        require(all(off_circuit[k] == val for k, val in on_circuit.items())
                and off_circuit["recurrent_E_switch"] == off_circuit["recurrent_I_switch"] == 0
                and off_circuit["nmda_conductance_scale"] == 1 and off_circuit["recurrence_disabled"],
                "Ablation changed a non-recurrent parameter")
        key = x["ref"], x["batch"]
        if key not in on_batches:
            prefix = f"{x['ref']}/1/human_outputs/batches/batch_{x['batch']:04d}/"
            meta, data = [on_lock["rehashed_native_files"][prefix + n] for n in ("batch.json", "activity.npz")]
            refs.update({prefix+"batch.json":meta, prefix+"activity.npz":data})
            on_batches[key] = load_trace(checked(meta), checked(data), x["batch"])
        if y["batch"] not in off_batches:
            prefix = f"human_outputs/batches/batch_{y['batch']:04d}/"
            meta, data = [off_archive.get(y["ref"], prefix+n) for n in ("batch.json", "activity.npz")]
            require(sha(data) == old["hashed_activity_archives"][prefix+"activity.npz"]["sha256"], "OFF archive bytes changed")
            off_batches[y["batch"]] = load_trace(meta, data, y["batch"])
        om, rates, outcomes = on_batches[key]
        vm, rates_off, outcomes_off = off_batches[y["batch"]]
        slot = x["slot"]
        require(om["setting"] == u["setting"] and vm["setting"] == v["setting"]
                and om["native_seed"] == vm["native_seed"] == x["seed"]
                and om["items"][slot]["index"] == vm["items"][slot]["index"] == i
                and np.array_equal(rates[slot], rates_off[slot]), "Observed paired Hz program differs")
        matched.append(u)
        on_choices.append(outcomes[slot])
        off_choices.append(outcomes_off[slot])
    on_choices, off_choices = np.asarray(on_choices), np.asarray(off_choices)
    keys = {(r["source_id"], r["noise_level"]) for r in matched}
    sources = Counter(k[0] for k in keys)
    require(len(matched) == len(keys) == 75 and len(sources) == 15 and set(sources.values()) == {5},
            "Missing one-to-one matched sources")
    fold, training, _ = partition(protocol, human, native, "source", 0)
    train = [r for r in training if (r["source_id"], r["noise_level"]) in keys]
    require(len(train) == 1500 and set(sources) <= set(fold["train_ids"]), "Expected original ownTRAIN subset only")
    target = make_target(train, 4, norms=fold["norms"])
    on = fixed_rows(matched, on_choices)
    disabled = fixed_rows(matched, off_choices)
    metrics = dict(recurrence_ON=choice_metrics(target, on), recurrence_OFF=choice_metrics(target, disabled))
    return save_new(new_path(output), dict(schema=SCHEMA, status="verified_archived_recurrence_pair", registration=bind(registration),
        source=bind(__file__), paired_paths=75, original_ownTRAIN_observations=1500, source_count=15, metrics=metrics,
        changed_choice_or_rejection_states=int(np.count_nonzero(np.any(on_choices != off_choices, axis=1))),
        on_archives=refs, off_archives=off_archive.used, held_outcomes_scored=False, new_native_simulations=0,
        raw_endpoint_scope_only=True, off_readout_qualified=False, recurrence_effect_scope="exact matched 75 R0 archived trials",
        final_model_accepted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    lock = stages.add_parser("register")
    lock.add_argument("--state", type=Path, required=True)
    evaluate = stages.add_parser("run")
    evaluate.add_argument("--registration", type=Path, required=True)
    evaluate.add_argument("--sha256", required=True)
    for p in (lock, evaluate):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.state, args.output) if args.stage == "register"
                     else run(args.registration, args.sha256, args.output)))
