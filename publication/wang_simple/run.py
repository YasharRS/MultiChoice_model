"""Reproduce the Appendix H comparison from the released sensory drives."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from . import accumulator, score
from .files import HERE, check_inputs, paths_digest, prepare_output, writecsv, writejson
from .verify import verify

LABELS = {"Human": "Human", "Wang": "Wang (R10)", "Accumulator": "Simple accumulator"}
MEASURES = ("accuracy_percent", "departure_ms", "confidence_0_100")
ERRORS = ("accuracy_MAE_pp", "departure_MAE_ms", "confidence_MAE")
NOISE = (68, 74, 80, 86, 92)


def simulation(t, reference, out, refit, independent):
    """Use separate random streams for selection and the final ten repeats."""
    k = t["k"]
    params = reference["parameters"]
    if refit:
        grid, development = accumulator.generate(t, 1)
        fit = accumulator.calibrate(t, grid, development, out)
        writejson(out / f"{k}_development.json", fit)
        for key, value in params.items():
            np.testing.assert_allclose(fit[key], value, rtol=0, atol=1e-7, err_msg=key)
        params = {key: fit[key] for key in params}
        del development
    writejson(out / f"{k}_parameters.json", params)
    _, evaluation = accumulator.generate(t, 2, params)
    paths = evaluation[0]
    digest = paths_digest(paths)
    if digest != reference["evaluation_paths_sha256"]:
        raise ValueError(
            f"Unexpected evaluation paths for {k} choices. Check the inputs and NumPy version."
        )
    np.savez_compressed(
        out / f"{k}_evaluation.npz", paths=paths, seed_family=[accumulator.SEED, k, 2]
    )
    count = verify(t, params, paths) if independent else 0
    gate = paths[:, : t["n"], 1] == params["gate_tick"]
    receipt = {
        "images": t["n"],
        "batches": t["batches"],
        "paths_including_controls": int(np.prod(paths.shape[:2])),
        "at_gate": int(gate.sum()),
        "evaluation_paths_sha256": digest,
        "independently_checked": count,
    }
    return params, paths, receipt


def add_rows(t, name, result, human_choices, tables):
    """Compute condition centers, repeat errors and data for the six panels."""
    k = t["k"]
    human = name == "Human"
    n = 20 if human else accumulator.REPS
    if result is None:
        # The public release has exact cell targets, but no individual participants.
        assert human
        m = t["target"]
        a, d, c = m.mean(axis=1)
        summary = {
            "k": k,
            "model": name,
            "accuracy_pct": a,
            "departure_ms": d,
            "confidence_100": c,
            "accuracy_MAE_pp": 0.0,
            "departure_MAE_ms": 0.0,
            "confidence_MAE": 0.0,
            "resolved": None,
            "trials": None,
            "C1_defined": None,
            "C1_total": None,
            "AUROC2": None,
            "correct_width_ms": None,
            "D_hard_minus_easy_ms": (m[1, 4::5] - m[1, ::5]).mean(),
            "image_Brier": None,
        }
        sem = None
    else:
        summary = score.calc(t, name, result, human_choices)
        m, raw = score.metrics(t, result, human)
        reps = np.array(
            [
                [accumulator.group(x, t["cell"]).reshape(k, 5).mean(0) for x in measure]
                for measure in raw
            ]
        )
        assert reps.shape == (3, n, 5) and np.isfinite(reps).all()
        sem = reps.std(axis=1, ddof=1) / np.sqrt(n)
        sem[np.ptp(reps, axis=1) == 0] = 0.0
    tables["comparison"].append(summary)
    for j in range(k * 5):
        mask = t["cell"] == j
        tables["by_condition"].append(
            {
                "k": k,
                "model": name,
                "category": t["classes"][j // 5],
                "noise_pct": NOISE[j % 5],
                "accuracy_pct": m[0, j],
                "D_ms": m[1, j],
                "C": m[2, j],
                "responses": "" if result is None else np.isfinite(result[1][:, mask]).sum(),
                "C1_defined": "" if result is None else np.isfinite(result[2][:, mask]).sum(),
            }
        )
    center = m.reshape(3, k, 5).mean(axis=1)
    for j, noise in enumerate(NOISE):
        row = {"task": f"{k}AFC", "series": LABELS[name], "noise_percent": noise, "unit_n": n}
        for i, metric in enumerate(MEASURES):
            row[metric] = center[i, j]
            row[metric + "_SEM"] = "" if sem is None else sem[i, j]
        tables["noise_values"].append(row)
    if not human:
        for j in range(n):
            one = tuple(x[j] for x in result)
            m_one = score.metrics(t, one)[0]
            ae, de, ce = np.abs(m_one - t["target"]).mean(1)
            tables["by_repeat"].append(
                {
                    "k": k,
                    "model": name,
                    "repeat": j + 1,
                    "accuracy_MAE_pp": ae,
                    "D_MAE_ms": de,
                    "C_MAE": ce,
                    "decided": np.isfinite(one[1]).sum(),
                    "C1_valid": np.isfinite(one[2]).sum(),
                }
            )
    return summary


def run(args):
    ref = json.loads((HERE / "reference.json").read_bytes())
    assert (ref["seed"], ref["repeats"]) == (accumulator.SEED, accumulator.REPS)
    check_inputs(args.assets)
    out = prepare_output(args.out, args.assets, args.human_data)
    receipt = {
        "r10_release": ref["r10_release"],
        "r10_refit": False,
        "accumulator_refit": args.refit,
        "seed": ref["seed"],
        "repeats": ref["repeats"],
        "individual_data": args.human_data is not None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "tasks": {},
    }
    tables = {
        name: []
        for name in (
            "comparison",
            "by_condition",
            "by_repeat",
            "differences",
            "matched",
            "original_map_sensitivity",
            "noise_values",
            "conditional_intervals",
        )
    }
    if args.human_data is None:
        print(
            "Using published aggregate targets. Individual human statistics and bootstrap intervals are unavailable."
        )
    for k in (3, 4):
        t = accumulator.task(k, args.assets)
        np.testing.assert_array_equal(np.unique(t["noise"]), NOISE)
        w = score.load_r10(t)
        h = score.load_humans(t, args.human_data) if args.human_data else None
        choices = h[0] if h is not None else None
        params, paths, stats = simulation(t, ref["tasks"][str(k)], out, args.refit, args.verify)
        s, original_map, guards = score.baseline(t, params, paths)
        assert guards["technical_pass"], guards
        stats["accumulator_checks"] = guards
        errors = {}
        for name, result in [("Human", h), ("Wang", w), ("Accumulator", s)]:
            rec = add_rows(t, name, result, choices, tables)
            if name != "Human":
                errors[name] = {metric: float(rec[metric]) for metric in ERRORS}
                print(
                    f"{k} choices, {name} MAEs (pp, ms, points)",
                    *(f"{v:.3f}" for v in errors[name].values()),
                )
        stats["errors"] = errors
        for metric in ERRORS:
            wang = errors["Wang"][metric]
            simple = errors["Accumulator"][metric]
            tables["differences"].append(
                {
                    "k": k,
                    "error": metric,
                    "Wang": wang,
                    "Accumulator": simple,
                    "accumulator_minus_Wang": simple - wang,
                }
            )
        tables["original_map_sensitivity"].append(
            score.calc(t, "Same_Wang_map_sensitivity", original_map, choices)
        )
        tables["matched"].extend(score.support(t, w, s))
        if h is not None:
            tables["conditional_intervals"].extend(score.bootstrap(t, h, w, s))
        receipt["tasks"][str(k)] = stats
    tables["noise_values"].sort(
        key=lambda r: (r["task"], r["noise_percent"], list(LABELS.values()).index(r["series"]))
    )
    check_inputs(args.assets)
    for name, rows in tables.items():
        if rows:
            writecsv(out / f"{name}.csv", rows)
    writejson(out / "verification.json", receipt)
    print("Verified comparison written to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, required=True, help="Extracted R10 GPU release directory"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory outside all inputs and the checkout"
    )
    parser.add_argument(
        "--human-data", type=Path, help="Optional authorized directory with screened DT3+C1 CSVs"
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Reproduce selection of the accumulator rule from development draws",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also recompute every evaluation path with a second crossing algorithm",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so all checks are enabled")
    run(args)


if __name__ == "__main__":
    main()
