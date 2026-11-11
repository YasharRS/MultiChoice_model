"""Repair the fold-only reporter without changing the registered K3 readout."""

from argparse import ArgumentParser
from pathlib import Path
import json
import time

from tools import fit_goal38_k3_same_time_stochastic_readout as readout

import numpy as np
from scipy.special import rel_entr


ORIGINAL = "cd49c33d50280c7e97db0743a599a79223c36afef0104a8d678ee530c766576a"
ORIGINAL_SOURCE = "b6abcfe750840e276ab6dd4bc9a84d7bf5f47c9c563ea16c2a74dc6bbb68da79"
SCHEMA = "goal38_K3_same_time_stochastic_readout_reporter_repair_v1"
NOISES = (.68, .74, .80, .86, .92)
original_report = readout.report_choice


def scoped_report(probability, target, weights, labels, noise):
    if len(probability) == 420:
        return original_report(probability, target, weights, labels, noise)

    readout.need(len(probability) in (135, 150), "Unexpected original inner diagnostic scope")
    jsd, accuracy = [], []
    for level in NOISES:
        for label in range(3):
            cell = (noise == level) & (labels == label)
            readout.need(int(cell.sum()) in (9, 10), "Unbalanced original inner cell")
            human = np.average(target[cell], axis=0, weights=weights[cell])
            model = np.average(probability[cell], axis=0, weights=weights[cell])
            middle = (human + model) / 2.
            jsd.append(float(np.sum((rel_entr(human, middle) + rel_entr(model, middle)) * .5) / np.log(2.)))
            accuracy.append(abs(model[label] - human[label]))
    brier = np.square(probability - target).sum(1)
    signed = np.average(probability - target, axis=0, weights=weights)
    return dict(fractional_target_Brier=float(np.average(brier, weights=weights)),
                choice_jsd=float(np.mean(jsd)), accuracy_mae=float(np.mean(accuracy)),
                max_response_bias=float(np.max(np.abs(signed[:3]))))


def lock(old_registration, output):
    cpu, wall = time.process_time(), time.perf_counter()
    old = readout.bound.archive.bind(old_registration)
    readout.need(old["sha256"] == ORIGINAL and readout.bound.archive.bind(readout.__file__)["sha256"] == ORIGINAL_SOURCE,
                 "Expected the untouched original registration and source")
    return readout.bound.publish(output, dict(
        schema=SCHEMA, status="technical_repair_locked", original_registration=old,
        original_source=readout.bound.archive.bind(readout.__file__), repair_source=readout.bound.archive.bind(__file__),
        failed_attempt=dict(exit_code=1, wall_seconds=2.8592712, process_seconds=None,
                            exact_failure="ValueError: Incomplete balanced cell",
                            cause="Original complete-context reporter called by fold-only diagnostic with fewer than 28 paths per cell",
                            failed_at="First inner validation report after the first scalar solve; no output was written",
                            process_cost_note="Process CPU time unavailable for failed attempt; measured command wall time retained"),
        repair="Use identical weighted metric definitions on original 9/10-image inner cells; preserve original reporter on all 420-path pooled primary and finite scores",
        scientific_policy_unchanged=True, one_retry_only=True,
        registration_process_seconds=time.process_time()-cpu, registration_wall_seconds=time.perf_counter()-wall))


def replay(registration, digest, output, proof):
    technical = readout.bound.archive.bind(registration)
    repair = readout.read(registration)
    readout.need(technical["sha256"] == digest and repair["schema"] == SCHEMA
                 and repair["repair_source"] == readout.bound.archive.bind(__file__)
                 and repair["original_registration"]["sha256"] == ORIGINAL
                 and repair["original_source"]["sha256"] == ORIGINAL_SOURCE
                 and not output.exists() and not proof.exists(), "Expected the exact one-time technical repair")
    cpu, wall = time.process_time(), time.perf_counter()
    readout.report_choice = scoped_report
    result = readout.evaluate(readout.checked(repair["original_registration"]), ORIGINAL, output)
    return readout.bound.publish(proof, dict(
        schema=SCHEMA, status="repair_execution_preserved", repair_registration=technical,
        result=result, pooled_reporter_unchanged=True, fit_and_decisions_unchanged=True,
        new_neural_repetitions=0, process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    register = stages.add_parser("register")
    register.add_argument("--original", type=Path, required=True)
    register.add_argument("--output", type=Path, required=True)
    run = stages.add_parser("replay")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.original, args.output) if args.stage == "register" else replay(
        args.registration, args.sha256, args.output, args.proof)
    print(json.dumps(result))
