"""Finalize the already submitted K4 reciprocal pilot from preserved exact-version files."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import time

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.score_goal40_k4_reciprocal_nmda import collect, load_preparation, score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def completed_inputs(preparation, wait):
    run = preparation.parent
    terminal, official = run / "terminal_deployment_01.json", run / "server_submission_validation_01.json"
    controller = run / "parallel_native_pilot_controller.json"
    while not terminal.is_file():
        if not wait:
            raise FileNotFoundError("Await full terminal backup from the existing exact-version controller")
        view = read(controller)
        age = datetime.now(timezone.utc) - datetime.fromisoformat(view["updated_at"])
        require(view["phase"] in ("parallel_dispatch", "exact_version_monitoring",
                                  "awaiting_server_metadata_reconciliation", "preserved_terminal")
                and age.total_seconds() < 900, "Existing monitor needs status reconciliation")
        time.sleep(25)
    return terminal, official


def finalize(preparation, digest, wait):
    prep_ref, prep, _, _ = load_preparation(preparation, digest)
    manifest_path = Path(prep['jobs_manifest']['path'])
    require(bind(manifest_path) == prep['jobs_manifest'], 'Prepared notebook manifest changed')
    manifest = read(manifest_path)
    run = preparation.parent
    state = run / "local_finalization_01.json"

    def stamp(phase, **fields):
        write_json(state, dict(phase=phase, preparation=prep_ref, recorded_at=now(), **fields))
        print(phase, flush=True)

    with state_lock(state):
        require(not state.exists(), "Prior finalization exists; reconcile the same attempt before running again")
        stamp("awaiting_preserved_terminal")
        try:
            terminal, official = completed_inputs(preparation, wait)
            finished = read(terminal)
            statuses = {job["job"]: finished["jobs"][job["job"]].get("status") for job in manifest["jobs"]}
            if any(value != "COMPLETE" for value in statuses.values()):
                stamp("native_execution_incomplete", terminal=bind(terminal), statuses=statuses)
                return 2
            stamp("verifying_native_artifacts", terminal=bind(terminal), official=bind(official))
            bank = run / "verified_native_01.json"
            collect(preparation, digest, terminal, official, bank)
            bank_ref = bind(bank)
            stamp("scoring_ownTRAIN", native_bank=bank_ref)
            result = score(preparation, digest, bank, bank_ref["sha256"], run / "paired_ownTRAIN_01")
            stamp("paired_ownTRAIN_review_ready", native_bank=bank_ref, comparison=result)
        except Exception as exc:
            stamp("local_finalization_failed", error=dict(type=type(exc).__name__, message=str(exc)))
            raise
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wait", action="store_true", help="Observe the existing exact-version monitor until preservation finishes")
    args = parser.parse_args()
    return finalize(args.preparation.resolve(strict=True), args.sha256, args.wait)


if __name__ == "__main__":
    raise SystemExit(main())
