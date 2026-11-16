"""Compare small RT and confidence readouts on the archived K4 screen."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import _native_group, _pool, endpoint_valid, make_target, truth
from tools.kaggle_parallel_vision import now, write_json
from tools.score_joint_conv3_wang import (
    REFERENCE, REFERENCE_SHA, WORK, bind, bound, endpoints, local_support, native_predictions,
)
from tools.summarize_pooled_human_fit import learn_noimage, predict_noimage


def fit(training, evaluation, target, columns, link, initial, lower, upper):
    def features(native):
        noise = np.array([native.rows[i]["noise_level"] for i in native.valid_indices])
        data = dict(noise=(noise-.80)/.12, latency=native.log_latency, gap=native.log_gap)
        return np.column_stack([np.ones(len(noise)), *(data[key] for key in columns)])

    def predict(x, coefficients, native):
        return _pool(link(x @ coefficients), *_native_group(native))

    inputs = features(training)
    result = least_squares(lambda b: predict(inputs, b, training)-target, initial, bounds=(lower, upper))
    if not result.success:
        raise ValueError(result.message)
    return result.x.tolist(), predict(features(evaluation), result.x, evaluation)


def interval_target(rows, norms):
    paired = [dict(r, reaction_time_s=float(r["reaction_time_s"])-float(r["decision_time_s"]))
              for r in rows if endpoint_valid(r, "DT") and endpoint_valid(r, "RT")
              and truth(r.get("valid_time_pair", True))]
    return make_target(paired, 4, norms=norms).means["RT"]


def main():
    task = "4class"
    work = WORK / "conv3_wang_joint_fit_20261113_01"
    panel_ref = bind(WORK/"pooled_human_fit_20261113_v47/panel_01.json")
    samples, screen, discovery, ids, fold, _ = local_support(bound(panel_ref), task, "screen")
    old = bound(bind(work/"goal_review.json"))
    baseline = next(row for row in old["screen_results"]
                    if row["task"] == task and "errors" in row)
    calibration = bound(baseline["score"])["shared_observer"]
    reference = bound(dict(path=str(REFERENCE), sha256=REFERENCE_SHA))["tasks"][task]["endpoints"]
    original = endpoints(reference, task, fold)
    train = make_native([r for r in original.values() if r["source_id"] in ids], 4)
    test = make_native([r for i,r in original.items() if i in samples], 4)
    h_train = make_target(discovery, 4, norms=fold["norms"])
    h_test = make_target(screen, 4, norms=fold["norms"])
    h_interval = interval_target(screen, fold["norms"])
    train_interval = interval_target(discovery, fold["norms"])
    predictions = native_predictions(test, calibration)
    base = {name: _pool(values, *_native_group(test)) for name, values in predictions.items()}
    mae = lambda x, y: float(np.mean(np.abs(x-y)))
    timing = {}
    for name, keys in (("constant", ()), ("noise", ("noise",)),
                       ("wang", ("latency", "gap")), ("noise_and_wang", ("noise","latency","gap"))):
        b, t = fit(train, test, train_interval, keys, np.exp, [0.]*(1+len(keys)),
                   [-1.4]+[-.4]*len(keys), [.7]+[.4]*len(keys))
        timing[name] = dict(parameters=b, interval_mae_ms=1000*mae(t,h_interval),
                            RT_mae_ms=1000*mae(base["DT"]+t,h_test.means["RT"]))
    controls = predict_noimage(learn_noimage(discovery,4), [noise for noise,_ in test.groups])["means"]
    confidence = {}
    for name, keys in (("noise", ("noise",)), ("wang", ("latency","gap")), ("noise_and_wang", ("noise","latency","gap"))):
        bounds = {"noise":(-5.,0.), "latency":(-5.,0.), "gap":(0.,5.)}
        b, c = fit(train, test, h_train.means["C"]/100., keys, expit,
                   [1.]+[0.]*len(keys), [-10.]+[bounds[k][0] for k in keys],
                   [10.]+[bounds[k][1] for k in keys])
        confidence[name] = dict(parameters=b, C_mae=mae(c*100,h_test.means["C"]))
    output = work/"k4_reporting_diagnostic_01.json"
    write_json(output, dict(status="exploratory_screen_comparison", recorded_at=now(), panel=panel_ref,
                            screen_images=len(samples), screen_human_observations=len(screen),
                            discovery_human_observations=len(discovery), reference=baseline["score"],
                            held_read=False, timing=timing, confidence=confidence,
                            fixed=dict(RT_mae_ms=1000*mae(base["RT"],h_test.means["RT"]), C_mae=mae(base["C"],h_test.means["C"])),
                            noise_only=dict(RT_mae_ms=1000*mae(controls["RT"],h_test.means["RT"]),
                                            C_mae=mae(controls["C"],h_test.means["C"]))))
    print(output)


if __name__ == "__main__":
    main()
