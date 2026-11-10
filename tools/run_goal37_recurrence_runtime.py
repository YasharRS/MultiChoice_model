"""Cause-verified CPU-validation runtime selection; scientific programs unchanged."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import run_goal37_recurrence_loop as retained
from tools.protected_kinetic_api import bind, read

BUILDER = "build_goal37_recurrence_jobs"
CPU = ROOT.parent / "work/wang_runtime/Scripts/python.exe"
EXPECTED = {"Brian2": "2.10.1", "numpy": "2.2.6"}


def validate(path):
    value = read(path)
    if (value.get("schema") != "goal37_recurrence_CPU_runtime_repair_v1"
            or value.get("only_changed_stage") != BUILDER
            or Path(value["CPU_validation_interpreter"]).resolve() != CPU.resolve()
            or value.get("expected_packages") != EXPECTED
            or value.get("scientific_sources_changed") is not False
            or value.get("new_optimizer_asks") != 0):
        raise ValueError("Only the documented existing CPU-validation environment may change")
    retained.checked(value["scientific_registration"])
    retained.checked(value["preserved_initial_requests"])
    required = {ROOT / "tools/run_goal37_recurrence_runtime.py", ROOT / "tools/run_goal37_recurrence_loop.py",
                ROOT / "tools/build_goal37_recurrence_jobs.py"}
    if {Path(item["path"]).resolve() for item in value["execution_sources"]} != required:
        raise ValueError("Bind the exact runtime adapter, frozen loop and unchanged builder")
    for binding in value["execution_sources"]:
        retained.checked(binding)
    retained.checked(value["prior_failure_review"])
    return value


def environment():
    code = "import importlib.metadata,json; print(json.dumps({n:importlib.metadata.version(n) for n in ('Brian2','numpy')}))"
    actual = json.loads(subprocess.check_output([str(CPU), "-B", "-c", code], cwd=ROOT, text=True, timeout=30))
    if actual != EXPECTED:
        raise ValueError("The existing validated Wang CPU environment changed")
    return actual


class RuntimeLoop(retained.Loop):
    def __init__(self, path, output, runtime_registration):
        self.runtime_registration = Path(runtime_registration).resolve()
        repair = validate(self.runtime_registration)
        if repair["scientific_registration"] != bind(path):
            raise ValueError("Runtime repair belongs to another scientific block")
        if retained.managed(output) != Path(repair["execution_output"]).resolve():
            raise ValueError("Runtime repair must resume its existing finite execution")
        previous = read(Path(output) / "recurrence_loop.json")
        if (previous.get("registration") != repair["scientific_registration"]
                or repair["preserved_initial_requests"] != bind(Path(output) / "wave_01/requests.json")):
            raise ValueError("Keep the exact scientific registration and initial requests")
        if not all(previous.get("steps", {}).get(key, {}).get("status") == "complete"
                   for key in ("initialize", "ask-01")):
            raise ValueError("Preserve the existing initialization and six initial reservations")
        environment()
        retained.INTERPRETERS["cpu_validation"] = CPU
        super().__init__(path, output)

    def step(self, key, module, arguments, *, interpreter="api", **kwargs):
        validate(self.runtime_registration)
        if module == BUILDER:
            if interpreter != "numerical":
                raise ValueError("Unexpected preparation interpreter contract")
            environment()
            interpreter = "cpu_validation"
        return super().step(key, module, arguments, interpreter=interpreter, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    repair = validate(args.execution_registration)
    path = retained.checked(repair["scientific_registration"])
    if args.inspect:
        print(json.dumps(dict(status="runtime_only_repair_verified", packages=environment(),
                              changed_stage=BUILDER, scientific_registration=repair["scientific_registration"],
                              new_asks=0, new_submissions=0)))
    else:
        raise SystemExit(RuntimeLoop(path, args.output, args.execution_registration).run())


if __name__ == "__main__":
    main()
