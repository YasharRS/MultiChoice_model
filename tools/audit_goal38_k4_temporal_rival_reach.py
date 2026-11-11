"""Audit timing-only rival reach on four-class source_0 TRAIN without fitting."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from behavioral.research.accumulated_readout import accumulate, decide, eligible_times
from behavioral.research.pooled_protocol import NOISES
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
CURRENT = WORK / "pooled_human_fit_20261111_v38"
STUDY = "goal38_K4_source0_temporal_rival_reach_v1"
TASK = "4class"
CLASSES = ("car", "cow", "cup", "pear")
EXPOSURE_MS = 250
EARLY_TICKS = 5000
BINS = np.rint(np.linspace(0., 10000., 31)).astype(int)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(sha(path) == ref["sha256"], f"Bound source changed: {path.name}")
    return path


def read_binding(ref):
    return read(checked(ref))


def write(output, record):
    output = Path(output).resolve()
    with state_lock(output):
        require(not output.exists(), "Preserve the first immutable registration or result")
        write_json(output, record)
    return bind(output)


def register(native, native_sha, output):
    require(sha(native) == native_sha, "Exact native bank digest required")
    bank = read(native)
    reg_ref = bind(ROOT / "research/GOAL38_PAIRED_RECURRENCE_BEHAVIORAL_REVIEW_20261111.json")
    reg = read_binding(reg_ref)
    require(bank["status"] == "verified" and bank["schema"] == "verified_goal38_paired_recurrence_R3_v1"
            and bank["preparation"] == reg["preparation"] and bank["native_paths"] == 3180
            and bank["human_outcomes_used"] is False, "Expected actual complete verified paired native bank")
    prior_rivals = bind(WORK / "goal37_k4_rival_availability_02/result.json")
    prior_route = bind(WORK / "goal37_k4_opponent_routing_01/result.json")
    prior_bound = bind(ROOT / "research/GOAL37_K4_READOUT_BOUND_REVIEW_20261111.json")
    prior = read_binding(prior_rivals)
    earlier = read_binding(prior["registration"])
    require(prior["status"] == "verified" and earlier["inputs"]["protocol"] == reg["protocol"]
            and prior["held_human_outcomes_read"] is False and not read_binding(prior_route)["CPU_evidence_screen_passed"],
            "Check original target bindings and avoid rerunning prior integrated/routing branches")
    oracle_score = bind(CURRENT / "K4_image_oracle_score_01.json")
    oracle = read_binding(oracle_score)["bank"]
    require(read_binding(oracle)["status"] == "verified", "Exact existing target-informed diagnostic required")
    return write(output, dict(
        schema=STUDY, status="locked_before_training_target_open", source=bind(__file__), recorded_at=now(),
        native=bind(native), recurrence_registration=reg_ref, protocol=reg["protocol"], context="source_0",
        existing_oracle=oracle, old_diagnostics=[prior_rivals, prior_route, prior_bound],
        train_aggregate=earlier["inputs"]["ownTRAIN_aggregate"], aggregate_denominator=11200,
        primary="For each ownTRAIN image and each option, test existence of any nonnegative convex weighting "
                "of its first and last 500 ms mean sensory Hz that makes the option uniquely strongest. "
                "Allowing a separate arbitrary weight for each image gives an optimistic bound on every shared two-epoch "
                "input gain or direct-evidence weighting policy. It is not a selected schedule or a bound on all possible "
                "neural effects of re-timing input. Compare with strict all-time-bin single-rival domination and direct 1000 ms dose.",
        neural="For the same images, check whether each option ever meets the already registered 250 ms exposure, 50 ms "
               "dwell, nominally calibrated separation and 1000 ms cutoff under actual ON/OFF R3. Independent retrospective "
               "times per path form an optimistic readout upper bound. Thresholds differ by mode, so this is secondary "
               "support under existing policies and not a pure physiological difference.",
        focal="All 20 original ownTRAIN class/noise cells, report high-noise cow alternatives (cup/pear combined and separate) "
              "without changing support, loss, or margins. Image-specific oracle is an intervention on input composition "
              "and a descriptive overlap only. Include only source_0 TRAIN images and compare actual paired R0.",
        held_outcomes_read=False, raw_human_rows_read=False, human_aggregate_opened=False,
        new_fits=0, new_native_paths=0, model_promotion=False, goal_complete=False))


def affine_reach(early, late):
    """Maximize the minimum class gap analytically over a 1D convex interval."""
    reachable = np.zeros(4, dtype=bool)
    best = np.full(4, -np.inf)
    for label in range(4):
        others = np.arange(4) != label
        base = late[label]-late[others]
        slope = early[label]-early[others]-base
        candidates = [0., 1.]
        for i, j in combinations(range(3), 2):
            difference = slope[i]-slope[j]
            if difference:
                t = (base[j]-base[i])/difference
                if 0. < t < 1.:
                    candidates.append(float(t))
        best[label] = np.max(np.min(base[None, :] + np.asarray(candidates)[:, None]*slope[None, :], axis=1))
        reachable[label] = best[label] > 1e-12
    return reachable, best


def temporal_input(rates):
    require(rates.shape == (30, 4) and np.all(np.isfinite(rates)) and np.min(rates) >= 0,
            "Finite physical input Hz required")
    width = np.diff(BINS)
    early_ticks = np.clip(EARLY_TICKS-BINS[:-1], 0, width)
    early, late = (early_ticks @ rates)/EARLY_TICKS, ((width-early_ticks) @ rates)/EARLY_TICKS
    reach, _ = affine_reach(early, late)
    dose = (early+late)/2.
    lead = (dose == np.max(dose)) & (dose > 0.)
    direct = lead if np.sum(lead) == 1 else np.zeros(4, bool)
    strictly_dominated = np.any(np.min(rates[:, :, None]-rates[:, None, :], axis=0) > 1e-12, axis=0)
    require(not np.any(strictly_dominated & reach), "An all-bin dominated rival won under positive mixing")
    return direct, reach, strictly_dominated


def aggregate_targets(binding, indices):
    """Open only the known original ownTRAIN rows of the saved aggregate member."""
    targets = {}
    with ZipFile(checked(binding)) as archive, archive.open("full.npy") as member:
        version = np.lib.format.read_magic(member)
        require(version in ((1, 0), (2, 0)), "Unsupported aggregate format")
        loader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = loader(member)
        require(shape == (720, 4) and not fortran and dtype == np.dtype("<f8"), "Aggregate geometry differs")
        start = member.tell()
        for i in sorted(indices):
            member.seek(start + i*32)
            count = np.frombuffer(member.read(32), dtype="<f8")*11200
            rounded = np.rint(count)
            require(count.shape == (4,) and np.all(count >= 0) and np.allclose(count, rounded, rtol=0, atol=1e-10)
                    and rounded.sum() == 20, "Original per-image target does not contain twenty choices")
            targets[i] = rounded.astype(int)
    return targets


def native_reach(activity, k, boundary):
    with np.load(activity, allow_pickle=False) as archive:
        counts, clock = archive["pool_counts"], archive["time_ms"]
        rates = archive["input_evidence"]*float(archive["gain_hz"])
    require(counts.shape == (20, k, 30000) and rates.shape == (20, 30, k), "Exact paired R3 native geometry required")
    data = accumulate(counts, clock)
    okay = eligible_times(data, EXPOSURE_MS) & (data.strength > boundary)
    reach = np.stack([np.any(okay & (data.leader == label), axis=1) for label in range(k)], axis=1)
    result = decide(data, EXPOSURE_MS, boundary)[:, 0].astype(int)
    return rates, reach, result


def read_rows(binding):
    with checked(binding).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def collect_paths(reg):
    fold = read_binding(reg["protocol"])["tasks"][TASK]["folds"]["source"][0]
    train, excluded = set(fold["train_ids"]), set(fold["validation_ids"])
    require(not train & excluded and fold["train_rows"] == 11200, "Use only the original source_0 ownTRAIN")
    bank = read_binding(reg["native"])
    pair_rows = [r for r in read_rows(bank["tasks"][TASK]["pairs"]) if r["source_id"] in train]
    require(len(pair_rows) == 1680 and len({(r["index"], r["repeat"]) for r in pair_rows}) == 1680,
            "All original ownTRAIN images with three actual paired streams required")
    controls = read_binding(reg["recurrence_registration"])["evaluation"]["readout_controls"][TASK]
    boundaries = {mode: controls[mode]["boundary"] for mode in ("ON", "OFF")}

    @lru_cache(maxsize=128)
    def activity(path, digest, mode):
        return native_reach(checked(dict(path=path, sha256=digest)), 4, boundaries[mode])

    results = {}
    for pair in pair_rows:
        i, rep = pair["index"], pair["repeat"]
        on, off = pair["original_ON"], pair["OFF_physical"]
        require(on["version"] == off["version"] == 1 and on["seed"] == off["seed"] and on["slot"] == off["slot"],
                "Native pairs must use the same physical streams")
        ref, mod = pair["original_ON_activity"], pair["OFF_activity"]
        ra, a, actual_a = activity(ref["path"], ref["sha256"], "ON")
        rb, b, actual_b = activity(mod["path"], mod["sha256"], "OFF")
        slot = on["slot"]
        require(np.array_equal(ra[slot], rb[slot]), "Actual paired sensory Hz differed")
        rates = ra[slot]
        if i not in results:
            results[i] = dict(source=pair["source_id"], label=pair["label"], noise=pair["noise_level"],
                              rates=rates, temporal=temporal_input(rates), modes={"ON":{}, "OFF":{}}, stream={})
        x = results[i]
        require(x["source"] == pair["source_id"] and x["label"] == pair["label"] and x["noise"] == pair["noise_level"]
                and np.array_equal(x["rates"], rates) and rep not in x["stream"], "Repetition changed image or schedule")
        x["modes"]["ON"][rep] = a[slot], actual_a[slot]
        x["modes"]["OFF"][rep] = b[slot], actual_b[slot]
        x["stream"][rep] = on
    require(len(results) == 560 and all(set(v["stream"]) == {0, 1, 2} for v in results.values()),
            "Exact paired R3 support is incomplete")
    return results, boundaries


def oracle_overlap(reg, reference, boundary):
    bank = read_binding(reg["existing_oracle"])
    require(bank["target_informed_same_cohort_diagnostic"] and not bank["eligible_as_final_model"], "Oracle scope changed")
    job, = read_binding(bank["jobs_manifest"])["jobs"]
    deployment = read_binding(bank["terminal"])["jobs"][job["job"]]
    path = checked(bank["inventory"])
    inv = WindowsArtifactInventory(path, job, deployment, path.parent.parent)
    require(not inv.unavailable and deployment["status"] == "COMPLETE" and deployment["version_number"] == 1,
            "Complete rehashed exact oracle archive required")
    retained = defaultdict(list)
    for row in read_rows(bank["candidate_endpoint"]):
        if row["index"] in reference:
            retained[row["physical_native_path"]["batch"]].append(row)
    variants = {}
    for batch, rows in retained.items():
        path = inv.get(f"human_outputs/batches/batch_{batch:04d}/activity.npz")
        rates, reach, actual = native_reach(path, 4, boundary)
        for row in rows:
            i, slot = row["index"], row["slot"]
            base = reference[i]
            require(i not in variants and row["paired_baseline_native_path"] == base["stream"][0]
                    and row["physical_native_path"]["ref"] == job["kernel_slug"]
                    and row["physical_native_path"]["version"] == 1 and row["repeat"] == 0
                    and row["source_id"] == base["source"] and row["label"] == base["label"] and row["noise_level"] == base["noise"],
                    "Oracle is not a verified pair of this ownTRAIN stimulus")
            variants[i] = dict(temporal=temporal_input(rates[slot]), reach=reach[slot],
                               fixed_locked_native_choice=row["choice"], accumulated_diagnostic_choice=int(actual[slot]))
    return variants


def availability(reference, target, indices, options, oracle=None):
    exact_human = sum(int(target[i][options].sum()) for i in indices)
    counts = dict(images=len(indices), human_observations=20*len(indices), human_rival_choices=exact_human)
    def supported(selector):
        return sum(int(target[i][options][selector(i)[options]].sum()) for i in indices)
    def eligible(selector):
        return sum(bool(np.any(selector(i)[options])) for i in indices)
    for name, col in (("fixed_dose", 0), ("optimistic_two_epoch", 1)):
        select = lambda i: reference[i]["temporal"][col]
        counts[name] = dict(rival_eligible_images=eligible(select), human_rival_choices_on_eligible_images=supported(select))
    counts["all_bin_strict_domination"] = dict(human_rival_choices_on_dominated_images=
        supported(lambda i: reference[i]["temporal"][2]))
    for mode in ("ON", "OFF"):
        selected = (0,) if oracle is not None else (0, 1, 2)
        def neural(i):
            return np.any([reference[i]["modes"][mode][r][0] for r in selected], axis=0)
        counts[mode] = dict(
            actual_choice_count=sum(reference[i]["modes"][mode][r][1] in options for i in indices for r in selected),
            any_eligible_path_count=sum(bool(np.any(reference[i]["modes"][mode][r][0][options])) for i in indices for r in selected),
            paths=len(indices)*len(selected), eligible_images=eligible(neural), human_rival_choices_on_eligible_images=supported(neural))
    if oracle is not None:
        counts["oracle_target_informed_ON"] = dict(
            optimistic_two_epoch_rival_eligible_images=eligible(lambda i: oracle[i]["temporal"][1]),
            fixed_dose_rival_eligible_images=eligible(lambda i: oracle[i]["temporal"][0]),
            any_eligible_path_count=eligible(lambda i: oracle[i]["reach"]),
            actual_locked_choice_count=sum(oracle[i]["fixed_locked_native_choice"] in options for i in indices),
            accumulated_diagnostic_choice_count=sum(oracle[i]["accumulated_diagnostic_choice"] in options for i in indices))
    return counts


def audit(registration, digest, output):
    require(sha(registration) == digest, "Exact prospective rival-audit lock required")
    reg = read(registration)
    require(reg["schema"] == STUDY and reg["status"] == "locked_before_training_target_open" and reg["source"] == bind(__file__)
            and reg["human_aggregate_opened"] is False and reg["held_outcomes_read"] is False,
            "Expected immutable train-only timing audit registration")
    for entry in reg["old_diagnostics"]:
        checked(entry)
    traces, boundaries = collect_paths(reg)
    oracle = oracle_overlap(reg, traces, boundaries["ON"])
    targets = aggregate_targets(reg["train_aggregate"], traces)
    table = []
    for noise in NOISES:
        for label in range(4):
            support = [i for i, v in traces.items() if v["noise"] == noise and v["label"] == label]
            require(len(support) == 28, "Original source_0 class/noise support differs")
            focal = [o for o in range(4) if o != label]
            selected = [i for i in support if i in oracle]
            row = dict(noise=noise, true_class=CLASSES[label],
                       alternatives={CLASSES[alt]:availability(traces, targets, support, [alt]) for alt in focal})
            if selected:
                row["oracle_R0_overlap"] = {CLASSES[alt]:availability(traces, targets, selected, [alt], oracle) for alt in focal}
            if noise == .92 and label == 1:
                row["focal_cup_or_pear"] = availability(traces, targets, support, [2,3])
                if selected:
                    row["focal_cup_or_pear_oracle_overlap"] = availability(traces, targets, selected, [2,3], oracle)
            table.append(row)
    return write(output, dict(
        schema=STUDY, status="verified_ownTRAIN_temporal_support_diagnostic", registration=bind(registration), source=bind(__file__),
        recorded_at=now(), native_pairs=1680, source_images=112, noisy_images=560, ownTRAIN_human_choices=11200,
        image_oracle_R0_train_overlap=len(oracle), boundaries=boundaries, cells=table,
        chosen_temporal_weight=None, shared_model_selected=False, raw_human_rows_read=False, held_outcomes_read=False,
        human_aggregate_opened=True, new_fits=0, new_native_paths=0, goal_complete=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    create = stages.add_parser("register")
    create.add_argument("--native", type=Path, required=True)
    run = stages.add_parser("audit")
    run.add_argument("--registration", type=Path, required=True)
    for stage in (create, run):
        stage.add_argument("--sha256", required=True)
        stage.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (register(args.native, args.sha256, args.output) if args.stage == "register"
              else audit(args.registration, args.sha256, args.output))
    print(json.dumps(result))

