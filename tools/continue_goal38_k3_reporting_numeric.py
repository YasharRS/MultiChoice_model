"""Complete one iteration-limited K3 TRAIN cell with the original fit guards."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import repair_goal38_k3_reporting_optimizer as solver
import numpy as np

from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read


SCHEMA = "goal38_k3_reporting_iteration_continuation_v1"
CONTEXT = "source_2"
ITERATIONS = 4000


def continue_cell(input_lock, digest, output):
    proof = bind(input_lock)
    d = read(input_lock)
    solver.require(proof["sha256"] == digest and d["task"] == "3class"
                   and d["status"] == "locked_ownTRAIN_fits" and not d["held_outcomes_used"]
                   and d["objective_parity_error"] < 1.e-11, "Exact independently checked K3 TRAIN repair required")
    repair = read(solver.checked(d["repair"]))
    solver.require(repair["schema"] == solver.SCHEMA and repair["source"] == bind(solver.__file__)
                   and repair["options"] == solver.OPTIONS, "Original repair source/options differ")
    bad = read(solver.checked(d["folds"][CONTEXT]))
    a = bad["fits"][solver.ARMS[1]]
    solver.require(a["status"] == "invalid" and not a["solver_success"] and a["iterations"] == solver.OPTIONS["maxiter"]
                   and "TOTAL NO. OF ITERATIONS REACHED LIMIT" in a["message"]
                   and a["projected_gradient_inf"] <= solver.CONFIG["max_projected_gradient"],
                   "Original documented iteration limit is the required continuation cause")
    options = dict(solver.OPTIONS, maxiter=ITERATIONS)
    output = solver.new_path(output)
    output.mkdir()
    registration = output / "registration.json"
    with state_lock(registration):
        write_json(registration, dict(schema=SCHEMA, status="locked_before_attempt", context=CONTEXT, source=bind(__file__),
            previous_attempt=d["folds"][CONTEXT], input_lock=proof, options=options, recorded_at=now(),
            previous_solution_not_saved=True, one_warm_restart_with_higher_iteration_limit=True,
            original_gradient_and_solver_success_guards=True, previously_valid_contexts_unchanged=True))
    plan = solver.load_registration(solver.checked(d["registration"]), d["registration"]["sha256"])
    with reserve(solver.WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = solver.inputs(plan, d["task"])
        native = native[:plan["tasks"][d["task"]]["images"]]
        with np.load(solver.checked(d["native_data"]), allow_pickle=False) as z:
            features = z["features"][:len(native)]
        values = solver.context_data(protocol, human, native, features, "source", 2)
        original = solver.OPTIONS
        try:
            solver.OPTIONS = options
            attempt = solver.retry(values, bad["fits"])
        finally:
            solver.OPTIONS = original
    result = output / f"{CONTEXT}.json"
    write_json(result, dict(bad, fits=dict(bad["fits"], **{solver.ARMS[1]: attempt}),
                           previous_attempt=d["folds"][CONTEXT], continuation=bind(registration)))
    lock = output / "TRAIN_lock.json"
    write_json(lock, dict(d, folds=dict(d["folds"], **{CONTEXT: bind(result)}), continuation=bind(registration),
                          previous_train_lock=proof, continuation_status=attempt["status"]))
    return bind(lock)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--TRAIN-lock", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(continue_cell(args.TRAIN_lock, args.sha256, args.output)))
