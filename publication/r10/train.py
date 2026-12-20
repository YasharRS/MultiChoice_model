"""Check the selected visual training protocol. --execute requests a new GPU fit."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from replay import HERE, ROOT, read, verify_release


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, choices=["3class", "4class"])
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--data-root", type=Path)
    cli.add_argument("--weights-root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    verify_release(args.task)
    sys.path.insert(0, str(ROOT))
    from vision import multiwinner_training as train
    from vision.config import resolve_roots

    job = read(HERE / args.task / "training.json")
    print(json.dumps(train.multiwinner_contract(job)))
    if not args.execute:
        return
    if not all([args.data_root, args.weights_root, args.out]):
        cli.error("Supply --data-root, --weights-root and --out for CUDA training")
    roots = resolve_roots(args.data_root, args.weights_root)
    if any(args.out.resolve().is_relative_to(p) for p in (*roots, ROOT)):
        cli.error("Use an output folder outside the repository and inputs")
    args.out.mkdir(parents=True, exist_ok=False)
    # The historical runner resolves mounted datasets. Bind explicit local roots instead.
    train.resolve_roots = lambda: roots
    result = train.run(job, args.out)
    split = read(HERE / args.task / "split.json")
    if any(result[k] != value for k, value in split.items()):
        raise RuntimeError("Training source split differs from the registered run")
    print(result["status"])


if __name__ == "__main__":
    main()
