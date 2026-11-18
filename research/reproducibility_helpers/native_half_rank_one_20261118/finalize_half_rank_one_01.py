"""Configure the frozen terminal finalizer for the exact half-input collector.

No observer/API/submission is created here. The existing exact observer must
already have written controller.json. Its terminal freeze, locks, actual child
process handle, timeout handling and native-bank identity checks stay unchanged.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import inspect
from pathlib import Path
import sys

REPO = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
HERE = Path(__file__).resolve().parent
ORIGINAL_FINALIZER = REPO / "tools/finalize_shared_rank_one_wang.py"
ORIGINAL_FINALIZER_SHA = "278d94363cad332990c3d081dc66e2d3c8032c2e19a24b5d9d80edbc2921cded"
HALF_COLLECTOR = HERE / "collect_half_rank_one_01.py"
HALF_SOURCE_DEPENDENCIES = [HERE / "half_rank_one_support_01.py", HERE / "prepare_half_rank_one_01.py",
    REPO / "tools/collect_shared_rank_one_wang.py", ORIGINAL_FINALIZER,
    REPO / "research/reproducibility_helpers/watch_shared_K3_connector_run.py",
    REPO / "tools/native_api_backoff.py"]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def configured_run_source(source):
    before = '    collector = ROOT / "tools/collect_shared_rank_one_wang.py"'
    after = '    collector = HALF_COLLECTOR'
    boundary = '    bindings = [pin(path) for path in dependencies]'
    expanded = '    dependencies.extend(HALF_SOURCE_DEPENDENCIES)\n' + boundary
    if source.count(before) != 1 or source.count(boundary) != 1 or after in source:
        raise ValueError("Frozen finalizer collector/dependency boundary changed")
    adapted = source.replace(before, after, 1).replace(boundary, expanded, 1)
    if adapted.replace(after, before, 1).replace(expanded, boundary, 1) != source:
        raise ValueError("Finalizer changed outside collector routing and added dependency pins")
    return adapted


def load_original():
    if sha256(ORIGINAL_FINALIZER.read_bytes()).hexdigest() != ORIGINAL_FINALIZER_SHA:
        raise ValueError("Frozen original terminal finalizer changed")
    from tools import finalize_shared_rank_one_wang as original
    if Path(original.__file__).resolve() != ORIGINAL_FINALIZER:
        raise ValueError("Wrong original terminal finalizer import")
    return original


def run(args):
    original = load_original()
    namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()),
                     HALF_COLLECTOR=HALF_COLLECTOR, HALF_SOURCE_DEPENDENCIES=HALF_SOURCE_DEPENDENCIES)
    source = configured_run_source(inspect.getsource(original.run))
    exec(compile(source, str(Path(__file__).resolve()) + ":collector_path_and_dependency_pins_only", "exec"), namespace)
    return namespace["run"](args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "observer", "output", "base-repo", "numerical-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=43200)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
