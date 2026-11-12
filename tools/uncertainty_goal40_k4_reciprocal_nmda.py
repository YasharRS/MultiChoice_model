"""Estimate paired choice uncertainty for the exact Goal40 K4 ownTRAIN pilot."""
from argparse import ArgumentParser
from pathlib import Path

# Load the registered scorer before NumPy to inherit its single-thread limits.
from tools import score_goal40_k4_reciprocal_nmda as pilot
from tools import uncertainty_goal38_paired_recurrence_choice as bootstrap
import numpy as np

from behavioral.research.pooled_observation import endpoint_valid
from behavioral.research.pooled_protocol import NOISES
from tools.compare_goal38_failure_directed_pilots import original_target
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_paired_recurrence_choice import validated_response
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K4_reciprocal_NMDA_ownTRAIN_choice_uncertainty_v1"
METRICS = (*pilot.CHOICE, *pilot.REJECT_BIAS)
DRAWS = bootstrap.DRAWS
SEED = bootstrap.SEED + 4


def grids(pairs, target):
    """Build matched source, noise, person, and physical repeat support."""
    sources = sorted({row["source_id"] for row in pairs})
    subjects = sorted({row["subject_id"] for row in target.rows})
    clusters = sorted({(p["baseline"]["seed"], p["baseline"]["slot"]) for p in pairs})
    source_index, person_index, cluster_index = (
        {key: i for i, key in enumerate(values)} for values in (sources, subjects, clusters)
    )
    require(len(sources) == 112 and len(subjects) == 20 and len(pairs) == 1680
            and len(clusters) <= pilot.CFG.batch_size and len({key[0] for key in clusters}) == 1,
            "Exact original K4 ownTRAIN cohort and common physical streams required")
    k = target.k
    native_shape = (len(sources), len(NOISES), len(pilot.REPEATS))
    labels = np.full(len(sources), -1)
    streams = np.full(native_shape, -1)
    native = np.zeros((len(pilot.ARMS), *native_shape, k + 2), dtype=bool)
    for row in pairs:
        reference, candidate = row["baseline"], row["measured_candidate"]["path"]
        key = reference["seed"], reference["slot"]
        i, n, rep = source_index[row["source_id"]], NOISES.index(row["noise_level"]), row["repeat"]
        require(rep in pilot.REPEATS and streams[i, n, rep] < 0 and key == (candidate["seed"], candidate["slot"])
                and reference["version"] == candidate["version"] == 1
                and labels[i] in (-1, row["label"]) and 0 <= row["label"] < k,
                "Candidate and reference do not share exact physical repeat and stimulus identity")
        labels[i] = row["label"]
        streams[i, n, rep] = cluster_index[key]
        for arm, value in enumerate((row["protected_response"], row["measured_candidate"]["response"])):
            result = validated_response(value, k)
            code = result["choice"] if result["choice"] >= 0 else k + int(result["timeout"])
            native[arm, i, n, rep, code] = True
    require(np.all(streams >= 0) and np.all(np.diff(np.sort(streams, axis=-1), axis=-1) > 0),
            "Every image needs three distinct matched streams")
    seen = np.zeros((len(subjects), len(sources), len(NOISES)), dtype=bool)
    human = np.zeros((*seen.shape, k + 2), dtype=bool)
    for row in target.rows:
        position = person_index[row["subject_id"]], source_index[row["source_id"]], NOISES.index(row["noise_level"])
        require(not seen[position] and labels[position[1]] == row["true_label_vision"],
                "Original human choices differ in source/noise/class identity")
        seen[position] = True
        if endpoint_valid(row, "choice"):
            human[position + (row["choice_vision"],)] = True
    require(seen.all(), "Incomplete original person/source/noise observations")
    return native, human, streams, labels, clusters


def evaluate(native, human, streams, labels, source_mass, person_mass, cluster_mass):
    repeats = bootstrap.normalize_repeats(cluster_mass, streams)
    k = native.shape[-1] - 2
    human_cells, predicted_cells = [], []
    for label in range(k):
        keep = labels == label
        human_cells.append(bootstrap.human_frequencies(human[:, keep], source_mass[:, keep], person_mass))
        predicted_cells.append(bootstrap.native_frequencies(native[:, keep], source_mass[:, keep], repeats[:, keep]))
    draws = len(source_mass)
    # Both original scoring pipelines order cells by noise, then class.
    observed = np.stack(human_cells, axis=2).reshape(draws, len(NOISES) * k, k + 2)
    predicted = np.stack(predicted_cells, axis=3).reshape(draws, len(pilot.ARMS), len(NOISES) * k, k + 2)
    return observed, predicted, bootstrap.metrics(observed[:, None], predicted, k)


def intervals(native, human, streams, labels, clusters, stored):
    rng = np.random.default_rng(SEED)
    source_groups = [np.flatnonzero(labels == label) for label in range(native.shape[-1] - 2)]
    n_sources, n_people, n_streams = len(labels), len(human), len(clusters)
    source_weights = bootstrap.cluster_counts(rng, source_groups, n_sources, DRAWS)
    person_weights = bootstrap.cluster_counts(rng, [np.arange(n_people)], n_people, DRAWS)
    stream_weights = rng.dirichlet(np.ones(n_streams), size=DRAWS)
    units = tuple(np.ones((DRAWS, n)) for n in (n_sources, n_people, n_streams))
    human_point, neural_point, point = evaluate(native, human, streams, labels, *(w[:1] for w in units))
    point_error = 0.
    for index, arm in enumerate(pilot.ARMS):
        base = stored["arms"][arm]["metrics"]
        require(base["condition_groups"] == [list((noise, label)) for noise in NOISES
                                              for label in range(native.shape[-1] - 2)],
                "Stored original condition ordering differs")
        for replay, original in ((human_point[0], base["human_response_matrix"]),
                                 (neural_point[0, index], base["native_response_matrix"]),
                                 (point[0, index], [base[name] for name in METRICS])):
            original = np.asarray(original, dtype=np.float64)
            require(replay.shape == original.shape and np.isfinite(original).all(),
                    "Stored original choice results must be complete")
            point_error = max(point_error, float(np.max(np.abs(replay - original))))
    require(point_error < 1e-12, "Independent weighted grids do not reproduce the exact original choice score")

    families = {}
    reference, candidate = map(pilot.ARMS.index, ("reference", "candidate"))
    for family, weights in zip(bootstrap.RESAMPLING, (
        (source_weights, units[1], units[2]), (units[0], person_weights, units[2]),
        (source_weights, person_weights, units[2]), (units[0], units[1], stream_weights),
    ), strict=True):
        _, _, scores = evaluate(native, human, streams, labels, *weights)
        require(np.isfinite(scores).all(), "A paired draw lost a required original choice cell")
        paired = scores[:, candidate] - scores[:, reference]
        lower, upper = np.percentile(paired, (2.5, 97.5), axis=0)
        estimates = point[0, candidate] - point[0, reference]
        families[family] = {name: dict(estimate=float(estimates[i]), lower=float(lower[i]), upper=float(upper[i]))
                            for i, name in enumerate(METRICS)}
    return families, point_error


def run(score_path, digest, output):
    score_ref = bind(score_path)
    score = read(score_path)
    require(score_ref["sha256"] == digest and score["schema"] == pilot.SCORE_SCHEMA
            and score["status"] == "paired_ownTRAIN_diagnostic" and score["source"] == bind(pilot.__file__)
            and score["task"] == pilot.archive.TASK and score["actual_paired_paths"] == 1680
            and score["held_outcomes_used"] is False and score["final_R10"] is False
            and score["human_fit_accepted"] is False, "Exact completed Goal40 pilot score required")
    prep_ref, prep, original, _ = pilot.load_preparation(checked(score["preparation"]),
                                                        score["preparation"]["sha256"])
    bank = read(checked(score["native_bank"]))
    pairs = bank["pairs"]
    require(bank["schema"] == pilot.SCHEMA and bank["status"] == "verified" and bank["source"] == score["source"]
            and bank["preparation"] == prep_ref and bank["registration"] == score["registration"] == prep["registration"]
            and bank["native_paths"] == len(pairs) == 1680 and bank["technical_anchors_used_as_data"] == 0
            and bank["human_outcomes_used"] is False and bank["final_R10"] is False,
            "Exact verified paired K4 bank required")
    checked(bank["terminal"])
    checked(bank["official"])
    require(len(bank["jobs"]) == 3 and all(job["version"] == 1 for job in bank["jobs"]),
            "Three verified exact-version manifests required")
    for job in bank["jobs"]:
        checked(job["inventory"])
    target, signature, norms = original_target(original, pilot.archive.TASK, pairs)
    require(signature == score["human_train_signature"] and score["norms"] == norms
            and len(target.rows) == score["original_human_rows"] == 11200,
            "Exact ownTRAIN human input and original scales required")
    data = grids(pairs, target)
    families, error = intervals(*data, score)
    return save_new(output, dict(
        schema=SCHEMA, status="verified_paired_ownTRAIN_choice_intervals", recorded_at=now(),
        source=bind(__file__), bootstrap_source=bind(bootstrap.__file__), comparison=score_ref,
        native_bank=score["native_bank"], registration=score["registration"],
        estimand="Candidate minus exact W0 reference, equally weighted across the original 20 class/noise cells.",
        intervals_95_percent=families, resampling_draws=DRAWS, seed=SEED, maximum_point_replay_error=error,
        original_human_rows=11200, original_sources=112, original_people=20,
        paired_native_paths=1680, physical_streams=len(data[-1]), original_native_seeds=1,
        source_clusters="Whole source image across all five noises, stratified within original true class.",
        subject_clusters="Whole original person across all sources and noises.",
        neural_clusters="Positive shared Bayesian masses over original seed/slot clusters, normalized within each "
                        "image. Both paired arms share each weight.",
        limitations="These separate ownTRAIN intervals condition on the observed cohort and one physical seed. "
                    "They are not held-out validation, observer uncertainty, or independent seed replication. "
                    "The registered point gates and original human–human margins are unchanged.",
        held_outcomes_used=False, final_R10=False, new_fits=0, new_native_paths=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.score, args.score_sha256, args.output))
