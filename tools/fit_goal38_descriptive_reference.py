"""Register and fit descriptive observation controls on the exact Goal38 corpus."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261111_v38.json"
OLD = ROOT / "research/HUMAN_FIT_GOAL_20261111_v37.json"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
NATIVE = WORK / "kaggle_parallel_vision"
REFERENCES = {
    "3class": ("goal33-Ax-native-20261104t233000z/verified_native_01/wang-g33ax-3c-t11_endpoints.jsonl",
               "bd1a5fbe0b9d77ca490781701b73b1bdef5a01834224890d36a79bf24c58e9ca",
               "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"),
    "4class": ("20261031t201300z-current-r10-20261101t213001z/verified_01/4class_endpoints.jsonl",
               "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c",
               "03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c"),
}
SCHEMA = "goal38_descriptive_reference_registration_v1"


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, f"Bound source changed: {path.name}")
    return path


def managed(path):
    path = path.resolve()
    require(path.is_relative_to(WORK.resolve()), "Use a scoped project work path")
    return path


def registration(output, selected_tasks, max_nfev):
    goal = read(GOAL)
    require(goal["revision"] == 38 and bind(PROTOCOL) == goal["original_protocol"],
            "Only the original protocol is eligible")
    protocol = read(PROTOCOL)
    trials = bind(Path(protocol["dataset"]["trials_path"]))
    require(trials["sha256"] == protocol["dataset"]["trials_sha256"], "Original trials changed")
    require(set(selected_tasks) <= set(REFERENCES) and selected_tasks and len(selected_tasks) == len(set(selected_tasks)),
            "Distinct original tasks are required")
    require(max_nfev in (400, 2000), "Use a registered operational evaluation limit")
    arms = {}
    for task in selected_tasks:
        relative, digest, mapping = REFERENCES[task]
        endpoint = bind(NATIVE / relative)
        require(endpoint["sha256"] == digest, f"{task} archived reference changed")
        arms[task] = dict(endpoint=endpoint, mapping_sha256=mapping, repeat=0, expected_images=int(task[0])*180)
    return dict(schema=SCHEMA, goal=bind(GOAL), original_goal=bind(OLD), protocol=bind(PROTOCOL), trials=trials,
        norms=read(OLD)["source0_TRAIN_tolerances"], source=bind(Path(__file__)), arms=arms, output=str(output),
        report_model="Original task-wise parametric pooled-mean observer, calibrated and scored descriptively on the entire cohort.",
        random_stream="Use archived actual repeat zero only for like-for-like screening.",
        no_image_control="Noise-level choice frequencies and mean DT/RT/C, equally pooled across classes on the same full corpus.",
        full_corpus=True, original_held_validation_untouched=True, new_native_paths=0,
        per_attempt_watchdog_seconds=30, max_nfev=max_nfev, selected_tasks=list(selected_tasks))


def register(path, output, selected_tasks, max_nfev):
    path, output = managed(path), managed(output)
    with state_lock(path):
        require(not path.exists() and not output.exists(), "Choose fresh registration and output")
        write_json(path, dict(registration(output, selected_tasks, max_nfev), recorded_at=datetime.now(timezone.utc).isoformat()))
    return bind(path)


def score_one(task, rows, spec, norms, out, seconds, max_nfev):
    import numpy as np
    from scipy.special import rel_entr
    from behavioral.pilot.observation import make_native
    from behavioral.research.pooled_observation import fit_staged, make_target
    from tools.fit_pooled_observation import read_native

    k = int(task[0])
    rows = [row for row in rows if row["task"] == task]
    expected = spec["expected_images"]
    support = Counter((row["source_id"], float(row["noise_level"]), int(row["true_label_vision"])) for row in rows)
    require(len(rows) == 20*expected and len(support) == expected and set(support.values()) == {20}
            and len({row["subject_id"] for row in rows}) == 20, "Incomplete original cohort coverage")
    endpoints = [r for r in read_native(checked(spec["endpoint"])) if r["repeat"] == spec["repeat"]]
    require(len(endpoints) == expected, "Wrong exact reference coverage")
    identity = endpoints[0]["setting"]
    keys = {(r["source_id"], r["noise_level"], r["label"]) for r in endpoints}
    require(len(endpoints) == expected and keys == set(support) and len({r["index"] for r in endpoints}) == expected
            and identity["mapping_sha256"] == spec["mapping_sha256"]
            and all(r["setting"] == identity and r["native_seed"] == 2026110201 for r in endpoints),
            "Native reference does not cover the same images, settings and repeat")
    target = make_target(rows, k, norms=norms)
    native = make_native(endpoints, k)
    fit = fit_staged(target, native, "parametric", deadline=time.monotonic()+seconds, max_nfev=max_nfev)
    endpoint_norms = dict(choice_jsd="choice_jsd", accuracy_mae="accuracy", DT_mean_mae_s="DT",
                          RT_mean_mae_s="RT", C_mean_mae="C")
    p = target.matrix
    by_noise = {}
    for noise in sorted({g[0] for g in target.groups}):
        idx = [i for i, g in enumerate(target.groups) if g[0] == noise]
        by_noise[noise] = (p[idx].mean(axis=0), {name: vals[idx].mean() for name, vals in target.means.items()})
    q = np.array([by_noise[g[0]][0] for g in target.groups])
    midpoint = .5*(p+q)
    labels = np.array([g[1] for g in target.groups])
    positions = np.arange(len(p))
    noise_only = dict(choice_jsd=float(np.mean(np.sum(.5*(rel_entr(p, midpoint)+rel_entr(q, midpoint)), axis=1))/np.log(2)),
                      accuracy_mae=float(np.mean(np.abs(p[positions, labels]-q[positions, labels]))))
    for name, units in (("DT", "_s"), ("RT", "_s"), ("C", "")):
        noise_only[name+"_mean_mae"+units] = float(np.mean(np.abs(target.means[name] -
                                                            [by_noise[g[0]][1][name] for g in target.groups])))
    m = native.matrix
    midpoint = .5*(p+m)
    native_choices = dict(choice_jsd=float(np.mean(np.sum(.5*(rel_entr(p, midpoint)+rel_entr(m, midpoint)), axis=1))/np.log(2)),
                          accuracy_mae=float(np.mean(np.abs(p[positions, labels]-m[positions, labels]))),
                          ties=int(sum(r["tie"] for r in endpoints)), timeouts=int(sum(r["timeout"] for r in endpoints)))
    result = dict(status=fit["status"], scope="descriptive_full_corpus", task=task, native_choice_metrics=native_choices, original_observations=len(rows),
                  original_stimuli=expected, archived_repeat=0, reference_setting=identity, fit=fit,
                  noise_only=noise_only, native_choice_fixed=True, new_native_paths=0,
                  parameters_fit_on_same_corpus=True, untouched_held_claim=False)
    if fit["status"] == "converged":
        fit["shape_parameters"]["source"] = "Full-corpus moments; fixed during descriptive mean calibration"
        data = fit["training"]
        result["reference_metrics"] = {key:data[key] for key in endpoint_norms}
        result["reference_within_original_margins"] = {k:data[k] <= norms[m] for k,m in endpoint_norms.items()}
        result["joint_with_original_choice_accuracy_weights"] = (
            .5*(data["choice_jsd"]/norms["choice_jsd"]+data["accuracy_mae"]/norms["accuracy"]) +
            .5*(data["DT_mean_mae_s"]/norms["DT"]+data["RT_mean_mae_s"]/norms["RT"]) +
            data["C_mean_mae"]/norms["C"])/3.
    path = out/(task+".json")
    write_json(path, result)
    return bind(path)


def run(path, digest):
    started = time.process_time()
    wall = time.monotonic()
    require(sha(path) == digest, "Exact registration required")
    plan = read(path)
    output = managed(Path(plan["output"]))
    require(plan == dict(registration(output, plan["selected_tasks"], plan["max_nfev"]), recorded_at=plan["recorded_at"]), "Registered setting changed")
    from behavioral.research.pooled_protocol import read_rows
    from threadpoolctl import threadpool_limits

    rows = read_rows(checked(plan["trials"]))
    require(len(rows) == 25200 and {r["task"] for r in rows} == set(REFERENCES), "Original observation totals differ")
    def one(task):
        try:
            with reserve(WORK / "cpu_fit_slots", timeout=30):
                return score_one(task, rows, plan["arms"][task], plan["norms"][task], output,
                                 plan["per_attempt_watchdog_seconds"], plan["max_nfev"])
        except (ValueError, TimeoutError, RuntimeError) as exc:
            failed = output/(task+".json")
            write_json(failed, dict(task=task, status="invalid_preserved", error_type=type(exc).__name__, message=str(exc)))
            return bind(failed)
    with state_lock(output.with_suffix(".lock")), threadpool_limits(limits=1):
        output.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            selected = plan["selected_tasks"]
            results = dict(zip(selected, pool.map(one, selected), strict=True))
        status = "complete" if all(read(r["path"])["status"] == "converged" for r in results.values()) else "incomplete_or_invalid"
        record = output/"comparison.json"
        write_json(record, dict(schema="goal38_descriptive_reference_result_v1", status=status, registration=bind(path),
                    results=results, original_corpus_rows=25200,
                    calibrated_rows=sum(3600*int(task[0]) for task in selected), new_native_paths=0, original_held_validation_untouched=True,
                    prototype_accepted=False, goal_complete=False,
                    process_seconds=time.process_time()-started, wall_seconds=time.monotonic()-wall))
    return bind(record)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("register")
    plan.add_argument("--registration", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--task", action="append", choices=REFERENCES)
    plan.add_argument("--max-nfev", type=int, choices=(400, 2000), default=400)
    execute = actions.add_parser("run")
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    out = register(args.registration, args.output, args.task or list(REFERENCES), args.max_nfev) if args.action == "register" else run(args.registration, args.sha256)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

