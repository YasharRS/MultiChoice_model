"""Reproduce the selected W0 connector on grouped discovery images and assess a no-image baseline."""
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import fit_k4_conv3_choice_distribution as original
from tools import review_goal47_k4_connector_pilot as pilot
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind


def reliability(data, valid, human_predictions, reference_predictions, no_image):
    focal = []
    for a,b in original.FOCAL:
        use = valid[(data.labels[valid]==a) & (data.noise[valid]==.92)]
        human = float(data.human[use,b].mean())
        values = [float(arm[use,b].mean()) for arm in (human_predictions,reference_predictions,no_image)]
        focal.append(dict(target=a, rival=b, validation_sources=len(use), observed=human,
                          candidate=values[0], incumbent_proxy=values[1], no_image=values[2],
                          respective_absolute_error=[abs(human-value) for value in values]))
    scores = [original.cross_entropy(data.human[valid],arm[valid])
              for arm in (human_predictions,reference_predictions,no_image)]
    return dict(valid_images=len(valid), candidate_log_loss=scores[0], incumbent_proxy_log_loss=scores[1],
                noise_only_log_loss=scores[2], focal=focal)


def main():
    wall,cpu=perf_counter(),process_time()
    _, proof = pilot.verify_input()
    connector = original.read(original.checked(proof["connector"]))
    settings = connector["selected"]
    lock = original.read(original.checked(connector["registration"]))
    panel = original.read(original.checked(proof["panel"]))
    protocol = original.read(original.checked(panel["protocol"]))
    rows, folds = original.select_scope(original.TASK,panel,protocol)
    ids = np.array([r["index"] for r in rows])
    inputs = original.task_inputs(original.TASK,original.checked(proof["panel"]))
    cache = original.load_case(original.checked(lock["visual"]),"trained","test_noisy","regional_sum")
    require = original.require
    require(cache["provenance"]["checkpoint_sha256"]==inputs["identity"]["checkpoint_sha256"]
            and connector["source"]==bind(original.__file__), "Protected vision or exact fitting source changed")
    for row in rows:
        raw = cache["rows"][row["index"]]
        require(all(raw[key]==row[key] for key in ("label","noise_level","source_id")), "Original stimulus row differs")
    coords = cache["matrices"]["times"][(ids[:,None]*30+np.arange(30)).ravel()]
    counts = coords.toarray().reshape(len(ids),30,400,9).sum(axis=-1)
    raw_rates = original.rates(inputs["model"].sparse_transform(cache,ids),inputs["gain"],inputs["contrast"])
    doses = np.cumsum(counts,axis=1)[:,original.WINDOWS-1]
    reference = np.cumsum(raw_rates*original.WIDTHS[None,:,None],axis=1)[:,original.WINDOWS-1]
    archive = original.rows_for(inputs["endpoints"],set(ids.tolist()),tuple(range(10)))
    require(len(archive)==len(ids)*10,"Protected discovery reference does not have R10 coverage")
    counts = np.array([np.bincount([archive[i,j]["choice"] for j in range(10)
                                   if archive[i,j]["choice"] >= 0],minlength=4) for i in ids])
    weights = np.divide(counts,counts.sum(axis=-1,keepdims=True),out=np.full(counts.shape,.25),
                        where=counts.sum(axis=-1,keepdims=True)>0)
    y,_,observations = original.observed_targets(protocol,original.TASK,rows)
    groups = np.array([folds[row["source_id"]] for row in rows])
    data = original.Data(doses,reference,np.array([r["label"] for r in rows]),
                         np.array([r["noise_level"] for r in rows]),y,weights,groups)
    x,before,after,no_image=(np.empty(shape) for shape in (reference.shape,y.shape,y.shape,y.shape))
    per_fold=[]
    with threadpool_limits(limits=1):
        for f in range(3):
            fit, valid = (np.flatnonzero(mask) for mask in (groups!=f,groups==f))
            selected, values, measured = original.fit_weights(data,fit,settings["fraction"],settings["features"])
            require(measured["converged"],"Selected fold did not converge")
            x[valid],after[valid],before[valid] = original.predict(data,valid,selected,values,
                                                        settings["fraction"],measured["slope"])
            for level in sorted(set(data.noise)):
                row = data.noise[valid] == level
                no_image[valid[row]] = y[fit[data.noise[fit]==level]].mean(axis=0)
            per_fold.append(reliability(data,valid,after,before,no_image))
        features, fitted, convergence = original.fit_weights(data,np.arange(len(ids)),settings["fraction"],
                                                              settings["features"])
    require(convergence["converged"],"Shared discovery weights did not converge")
    with np.load(original.checked(connector["events"]),allow_pickle=False) as original_events:
        np.testing.assert_array_equal(original_events["feature_channel"][::9],features)
        np.testing.assert_allclose(original_events["event_weights"],np.repeat(fitted,9,axis=0),rtol=1e-9,atol=1e-12)
    rescored = original.diagnostics(data,(after,reference),x,before)
    locked = settings["discovery_cv"]
    for key in ("reference_log_loss","candidate_log_loss","log_loss_gain","reference_JSD","candidate_JSD"):
        np.testing.assert_allclose(rescored[key],locked[key],rtol=0,atol=1e-9)
    require(rescored["easy"]==locked["easy"],"Source-group easy input guard changed")
    for got, recorded in zip(rescored["focal"],locked["focal"],strict=True):
        np.testing.assert_allclose(got["gain"],recorded["gain"],rtol=0,atol=1e-9)
    pooled = reliability(data,np.arange(len(ids)),after,before,no_image)
    result = dict(schema="goal47_k4_disjoint_discovery_replay_v1", status="exact_selected_candidate_replayed",
                  source=bind(__file__), physical_preflight=bind(pilot.OUT/"k4_choice_distribution_preflight_01.json"),
                  fit_source=connector["source"], registration=connector["registration"],
                  connector=proof["connector"], visual=lock["visual"],images=len(ids), observations=observations,
                  distinct_groups=len(folds), grouped_folds=per_fold, pooled=pooled,
                  screen_human_outcomes_read=False, confirmation_human_outcomes_read=False,
                  outer_held_outcomes_read=False, new_neural_paths=0, native_selection_changed=False,
                  scope="Same protected group folds as the producing fit. This is conditional on a chosen proxy "
                        "pipeline and only localizes the strength of the proposal, with no change to eligibility.",
                  process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now())
    print(save_new(pilot.OUT/"k4_choice_distribution_discovery_replay_01.json",result))
    for row in [*per_fold,pooled]:print(row)


if __name__=="__main__":
    main()
