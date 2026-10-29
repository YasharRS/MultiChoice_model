"""Source-grouped clean TRAIN split and prespecified calibration candidates."""
from .data import fingerprint


def calibration_candidates():
    return [dict(method=method,gain_multiplier=gain,base_rate_hz=40.)
            for method in ("sum","globalmax") for gain in (.5,1.,2.,4.,8.)]


def prepare_split_manifest(samples,classes,seed=0,holdout_fraction=.2,calibration_per_class=10):
    import numpy as np
    if not 0 < holdout_fraction < 1 or calibration_per_class < 1:
        raise ValueError("Invalid holdout/calibration size")
    if any(row.get("split") != "train_clean" or float(row["noise_level"]) != 0 for row in samples):
        raise ValueError("Calibration splitting accepts only clean TRAIN rows")
    groups = {}
    for i,row in enumerate(samples):
        source,label = row["source_id"],row["label"]
        if label not in range(len(classes)) or row["class_name"] != classes[label]:
            raise ValueError("Class labels are not aligned")
        if source in groups and groups[source][0] != label:
            raise ValueError("A source appears with conflicting labels")
        groups.setdefault(source,(label,[]))[1].append(i)
    rng = np.random.default_rng(seed)
    fit,holdout,calibration = [],[],[]
    for label in range(len(classes)):
        sources = sorted(s for s,(y,_) in groups.items() if y == label)
        order = rng.permutation(len(sources))
        count = int(np.ceil(len(sources)*holdout_fraction))
        if count < calibration_per_class or count >= len(sources):
            raise ValueError("Insufficient independent clean TRAIN sources")
        chosen = [sources[i] for i in order[:count]]
        for source in chosen:
            holdout.extend(groups[source][1])
        # One row per selected independent source, not multiple views of one source.
        calibration.extend(groups[source][1][0] for source in chosen[:calibration_per_class])
        for i in order[count:]:
            fit.extend(groups[sources[i]][1])
    result = dict(schema="bridge_clean_train_split_v1",seed=seed,holdout_fraction=holdout_fraction,
                  classes=list(classes),fit_indices=sorted(fit),holdout_indices=sorted(holdout),
                  calibration_indices=calibration,calibration_per_class=calibration_per_class,
                  source_manifest_sha256=fingerprint(samples))
    for role in ("fit","holdout","calibration"):
        result[role+"_source_ids"] = [samples[i]["source_id"] for i in result[role+"_indices"]]
    return result


def select_candidate(results):
    import math
    if not results or any(not math.isfinite(r["balanced_accuracy"]) for r in results):
        raise ValueError("Calibration needs finite scores")
    return min(results,key=lambda r:(-r["balanced_accuracy"],r["gain_multiplier"],0 if r["method"] == "sum" else 1))
