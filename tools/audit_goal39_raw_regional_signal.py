"""Check image signal in frozen regional first-spike counts upstream of RFF."""
from argparse import ArgumentParser
from pathlib import Path

from tools import audit_goal39_image_choice_localization as probe
import numpy as np
from scipy import sparse

from bridge.frozen_case_data import load_case
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_raw_regional_choice_signal_v1"
MANIFESTS = {
    "3class": ("94123d98c5f6323ec1e4bee26fe733df4717e021dc6ca8a9e948c9e4399410ad",
               "616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966"),
    "4class": ("a79fa5996a670e2a91acf1bc824bc82cc2ca5341e5e2c9c1c0357f54cab01b98",
               "295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b"),
}


def register(signal_path, output):
    signal = read(signal_path)
    require(signal["status"] == "ownTRAIN_human_split_signal_complete" and not signal["held_outcomes_read"],
            "Human agreement prerequisite differs")
    manifests = {}
    for task, (digest, checkpoint) in MANIFESTS.items():
        path = probe.WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json"
        ref = bind(path)
        require(ref["sha256"] == digest and read(path)["cases"]["trained"]["checkpoint_sha256"] == checkpoint,
                "Frozen visual provenance differs")
        manifests[task] = ref
    return save_new(output, dict(schema=SCHEMA, status="locked_before_raw_stage_scoring", source=bind(__file__),
                    human_signal=bind(signal_path), manifests=manifests, raw_features="3600 regional cumulative first-spike "
                    "counts, three registered physical time summaries with original bin weights",
                    ownTRAIN_only=True, permutations=probe.PERMUTATIONS, fixed_ridge=probe.RIDGE,
                    multiplicity="Holm across four prespecified raw-stage endpoints; follow-up family",
                    recorded_at=now()))


def raw_epochs(matrix, ids, lengths):
    selected = matrix[(np.asarray(ids)[:, None]*30 + np.arange(30)).ravel()]
    require(selected.shape == (len(ids)*30, 3600), "Selected frozen raw region shape differs")
    chunks = []
    for start, end in probe.EPOCHS:
        weights = np.zeros(30)
        # Each event contributes to the subsequent cumulative states within the epoch.
        weights[:end] = np.cumsum(np.r_[np.zeros(start), lengths[start:end]][::-1])[::-1]
        weights /= lengths[start:end].sum()
        transform = sparse.kron(sparse.eye(len(ids), format="csr"), weights[None, :], format="csr")
        chunks.append((transform @ selected).toarray())
    return np.concatenate(chunks, axis=1)


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["source"] == bind(__file__) and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_raw_stage_scoring", "Exact raw-stage registration required")
    human_lock = read(checked(read(checked(lock["human_signal"]))["registration"]))
    first = read(checked(human_lock["diagnostic"]))
    probe_lock = read(checked(first["registration"]))
    results = {}
    with reserve(probe.WORK/"cpu_fit_slots", timeout=30):
        for task, (name, n) in probe.TASKS.items():
            adapter = probe.importlib.import_module(name)
            require(bind(adapter.__file__) == probe_lock["adapters"][task], "Frozen task adapter changed")
            data = adapter.load()
            path = checked(lock["manifests"][task])
            loaded = load_case(path, "trained", "test_noisy", "regional_sum")
            require(loaded["provenance"]["checkpoint_sha256"] == MANIFESTS[task][1], "Protected weights differ")
            for index, source, label, noise in zip(data["ids"], data["sources"], data["labels"], data["noise"], strict=True):
                row = loaded["rows"][index]
                require((row["row_index"], row["source_id"], row["label"], row["noise_level"]) ==
                        (index, source, label, noise), "Cached spatial first-spikes do not match the model stimulus")
            _, target, labels, cell, inner, blocks = probe.prepare(data, int(task[0]), n)
            x = raw_epochs(loaded["matrices"]["times"], data["ids"], data["lengths"])
            del loaded
            shuffled = probe.permutations(blocks, n)
            result = probe.evaluate_stage(x, target[shuffled], labels, cell, inner)
            results[task] = dict(images=n, original_observations=20*n, feature_count=x.shape[1], outcomes=result)
            print(task, "raw-region diagnostic complete", flush=True)
    all_tests = sorted((value["permutation_tail_fraction"], task, endpoint) for task,row in results.items()
                       for endpoint,value in row["outcomes"].items())
    cumulative = 0.
    for index, (p, task, endpoint) in enumerate(all_tests):
        cumulative = max(cumulative, min(1., p * (len(all_tests)-index)))
        test = results[task]["outcomes"][endpoint]
        test["holm_p"] = cumulative
        test["supported_positive_gain"] = bool(test["gain"] > 0 and cumulative <= .05)
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_raw_region_signal_complete",
        registration=bind(registration), tasks=results, held_outcomes_read=False, new_native_paths=0,
        interpretation="This probe measures information recoverable by the specified regression. "
                       "Differences across feature sets do not identify a causal bottleneck.", recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    lock.add_argument("--human-signal", type=Path, required=True)
    score = sub.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for action in (lock, score):
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.human_signal, args.output) if args.action == "register"
          else run(args.registration, args.sha256, args.output))
