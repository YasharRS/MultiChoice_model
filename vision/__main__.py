"""Command-line frozen-vision runner."""
import argparse
import json

from .workflow import run_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=("3class", "4class"), default=["3class", "4class"])
    parser.add_argument("--profiles", nargs="+", choices=("v31_reference", "gray_background"),
                        default=["v31_reference", "gray_background"])
    parser.add_argument("--data-root")
    parser.add_argument("--weights-root")
    parser.add_argument("--output-root", default="vision_outputs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--smoke-sources", type=int, default=0)
    parser.add_argument("--full-spatial", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    rows = run_experiments(tasks=args.tasks, profiles=args.profiles, data_root=args.data_root,
        weights_root=args.weights_root, output_root=args.output_root, device=args.device,
        full_spatial=args.full_spatial, smoke_sources=args.smoke_sources,
        torch_threads=args.torch_threads, evaluate=not args.extract_only)
    print(json.dumps(rows, indent=2))
    if any(r["status"] == "failed" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
