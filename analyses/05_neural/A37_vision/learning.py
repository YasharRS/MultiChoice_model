"""Audit the frozen visual checkpoints and TRAIN-source diagnostics. No inference or fitting."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "publication/r10"
PINS = ROOT / "analyses/05_neural/A14_conv3/files/learned_updates.json"
SHAPES = [(4, 2, 5, 5), (400, 4, 16, 16), (400, 400, 5, 5)]


def check(value, msg):
    if not value:
        raise ValueError(msg)


def read_json(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    check(sha256(path.read_bytes()).hexdigest() == digest, "Artifact identity mismatch")


def kernels(path):
    # For these four SHA-pinned archives, storage 1, 2 and 3 contain the
    # contiguous float32 kernels. No pickled objects are deserialized.
    with ZipFile(path) as archive:
        base = archive.namelist()[0].split("/")[0]
        return [np.frombuffer(archive.read(f"{base}/data/{i}"), dtype="<f4").reshape(shape)
                for i, shape in enumerate(SHAPES, 1)]


def audit(task, assets, checkpoints, tables):
    pin = read_json(PINS)[task]
    run = RELEASE / task
    split, job, extraction = [read_json(run / (f + ".json")) for f in ("split", "training", "extraction")]
    checkpoint = extraction["checkpoint"]
    asset = assets / task
    start = checkpoints / task / pin["initial"]
    verify(start, pin["initial_sha256"])
    verify(asset / "training.json", pin["metadata_sha256"])
    verify(asset / "update.npy", pin["update_sha256"])
    meta = read_json(asset / "training.json")
    check(meta["trained"] and meta["task"] == task and meta["classes"] == checkpoint["classes"]
          and checkpoint["profile"] == meta["preprocessing"] == "gray_background"
          and checkpoint["model_settings"] == meta["model_settings"] == job["training_initial_model_settings"]
          and checkpoint["checkpoint_sha256"] == meta["weight_sha256"] == pin["original_trained_sha256"]
          and checkpoint["checkpoint_metadata_sha256"] == pin["metadata_sha256"]
          and checkpoint["parameter_sha256"] == meta["parameter_sha256"] == pin["state_sha256"]
          and job["expected_checkpoint_sha256"][task] == pin["initial_sha256"]
          and meta["geometry"] == [30, 400, 15, 15], "Unexpected release identity")
    init = kernels(start)
    delta = np.load(asset / "update.npy", allow_pickle=False)
    check(delta.shape == SHAPES[-1] and delta.dtype == np.float64, "Wrong Conv3 update")
    final = [*init[:2], (init[-1] + delta).astype("<f4")]
    np.testing.assert_array_equal(final[-1].astype(float) - init[-1], delta)
    # Optional independent tensor comparison when the original trained .net is present.
    originals = [p for p in (checkpoints / task).glob("*.net")
                 if sha256(p.read_bytes()).hexdigest() == pin["original_trained_sha256"]]
    if originals:
        for observed, expected in zip(kernels(originals[0]), final):
            np.testing.assert_array_equal(observed, expected)
        print(task, "All three reconstructed tensors match the original trained checkpoint.")
    for i, (before, after) in enumerate(zip(init, final), 1):
        if i < 3:
            check(sha256(before.tobytes()).hexdigest() == meta["frozen_layers"][str(i)],
                  "Inconsistent lower-layer weights")
        a, b = before.astype(float), after.astype(float)
        d = b - a
        tables["layers"].append(dict(task=task, layer=f"Conv{i}", channels_out=a.shape[0],
            channels_in=a.shape[1], kernel_width=a.shape[2], weights=a.size,
            channels_changed=int(np.any(d != 0, axis=(1, 2, 3)).sum()),
            weights_changed=int((d != 0).sum()), increased=int((d > 0).sum()), decreased=int((d < 0).sum()),
            mean_abs_change=np.abs(d).mean(), initial_mean=a.mean(), selected_mean=b.mean(),
            initial_cw=(a*(1-a)).mean(), selected_cw=(b*(1-b)).mean(),
            initial_exact_bound_pct=100*((a == 0) | (a == 1)).mean(),
            selected_exact_bound_pct=100*((b == 0) | (b == 1)).mean()))
    thresholds = meta["channel_thresholds"]
    cap = thresholds["scalar_cap"]
    mass = init[-1].astype(float).sum(axis=(1, 2, 3))
    values = np.minimum(cap, 0.5 * mass).astype("<f4")
    np.testing.assert_array_equal(values, thresholds["values"])
    check(sha256(values.tobytes()).hexdigest() == thresholds["sha256"]
          == checkpoint["channel_threshold_sha256"] and thresholds["frozen_during_training"],
          "Conv3 threshold discrepancy")

    policy, cats = meta["policy"], meta["classes"]
    wins = np.asarray(policy["winner_counts"])
    mapping = np.asarray(policy["mapping"])
    totals = policy["totals"]
    check(wins.sum() == totals["winner_updates"] == totals["reward"] + totals["punish"],
          "Update accounting mismatch")
    changed = (delta != 0).sum(axis=(1, 2, 3))
    displacement = np.abs(delta).sum(axis=(1, 2, 3))
    keep = np.arange(len(wins)) != displacement.argmax()
    np.testing.assert_array_equal(wins > 0, changed > 0)
    for i, cat in enumerate(cats + ["all"]):
        mask = mapping == i if cat != "all" else np.ones(len(mapping), bool)
        v, w = values[mask], wins[mask]
        t = np.sort(w)[::-1]
        tables["channels"].append(dict(task=task, teaching_group=cat, channels=len(w),
            threshold_min=float(v.min()), threshold_median=float(np.median(v)),
            threshold_cap=cap, at_cap=int((v == cap).sum()),
            channels_updated=int((w > 0).sum()), winner_updates=int(w.sum()),
            top_decile_size=int(np.ceil(.1*len(t))),
            top_decile_win_pct=100*t[:int(np.ceil(.1*len(t)))].sum()/t.sum(),
            weights_changed=int(changed[mask].sum()), abs_change_sum=displacement[mask].sum(),
            winner_pct=100*w.sum()/wins.sum(),
            initial_mass_pct=100*mass[mask].sum()/mass.sum(),
            abs_change_pct=100*displacement[mask].sum()/displacement.sum(),
            abs_change_pct_excluding_largest=100*displacement[mask & keep].sum()/displacement[keep].sum(),
            net_mass_change_pct=100*delta[mask].sum()/mass[mask].sum()))

    train, val, probe = [set(split[f"{key}_sources"]) for key in ("training", "validation", "probe")]
    test = {row["source_id"] for row in extraction["rows"]}
    check(not (train & val or train & test or val & test) and probe <= train,
          "Source-view split mismatch")
    counts = Counter(v.split("/")[0] for v in val)
    check(all(counts[c] == 75 for c in cats) and len(probe) == 50*len(cats)
          and len(train) == 299*len(cats) and len(test) == 36*len(cats), "Source counts differ")

    def objects(views):
        return {view.split("-")[0] for view in views}

    rows = meta["diagnostic"]["records"]
    check([round(100*r["noise"]) for r in rows] == [0, 68, 74, 80, 86, 92], "Diagnostic levels")
    for r in rows:
        np.testing.assert_allclose(np.mean(r["recall"]), r["balanced_accuracy"], rtol=0, atol=1e-14)
        check(r["n"] == len(val), "Diagnostic coverage mismatch")
        for cat, accuracy in zip(cats + ["all"], r["recall"] + [r["balanced_accuracy"]]):
            tables["probe"].append(dict(task=task, replacement_pct=round(100*r["noise"]), category=cat,
                accuracy_pct=100*accuracy, n_validation=r["n"] if cat == "all" else counts[cat],
                no_activity_total=r["zero_activity"] if cat == "all" else "", chance_pct=100/len(cats)))
    np.testing.assert_allclose(np.mean([r["balanced_accuracy"] for r in rows]), meta["diagnostic"]["score"])
    fit_presentations = sum(totals[f"images_class_{i}"] for i in range(len(cats)))
    check(fit_presentations == meta["epoch"]*len(train), "Inconsistent training exposure")
    tables["summary"].append(dict(task=task, selected_epoch=meta["epoch"], training_views=len(train),
        validation_views=len(val), probe_views=len(probe), evaluation_views=len(test),
        training_objects=len(objects(train)), validation_objects=len(objects(val)),
        evaluation_objects=len(objects(test)), train_eval_common_views=len(train & test),
        train_validation_common_views=len(train & val), validation_eval_common_views=len(val & test),
        train_eval_common_objects=len(objects(train) & objects(test)),
        validation_eval_common_objects=len(objects(val) & objects(test)),
        training_presentations=fit_presentations, presentations_updated=totals["images_with_update"],
        reward_winners=totals["reward"], punish_winners=totals["punish"],
        mean_noisy_validation_pct=100*np.mean([r["balanced_accuracy"] for r in rows[1:]]),
        worst_category_mean_noisy_recall_pct=100*np.mean([r["recall"] for r in rows[1:]], axis=0).min(),
        mean_six_levels_pct=100*meta["diagnostic"]["score"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "checkpoints", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    tables = {k: [] for k in ("layers", "channels", "summary", "probe")}
    for task in ("3class", "4class"):
        audit(task, args.assets, args.checkpoints, tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, records in tables.items():
        with (args.out / f"learning_{key}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print("Verified both tasks, 800 channel thresholds and saved validation diagnostics.")


if __name__ == "__main__":
    main()
