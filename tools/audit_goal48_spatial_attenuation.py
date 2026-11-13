"""Measure trial-level spatial attenuation in the frozen sensory rates without human outcomes."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.diagnose_goal47_focal_input import integrate
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, TICKS, WORK, bind, checked, evaluate, rates, read, require, task_inputs
from tools.score_goal47_direct_choices import FOCAL


SCOPES = (("first_100ms", 100), ("first_250ms", 250), ("first_500ms", 500), ("full_1000ms", 1000))
TASKS = ("3class", "4class")


def spatial_masks():
    masks = np.ones((6, 3, 3), dtype=np.float64)
    for i in range(3):
        masks[i, i, :] = .5
        masks[i+3, :, i] = .5
    masks = masks.reshape(6, 9)
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.full(9, 5.))
    return masks


def leads(dose, option):
    return (dose.argmax(axis=-1) == option) & ((dose == dose.max(axis=-1, keepdims=True)).sum(axis=-1) == 1)


def report(task):
    config = task_inputs(task, OUT / "panel_01.json")
    rate_ref = bind(OUT / f"rates_{task}.json")
    receipt = read(checked(rate_ref))
    feature = read(checked(receipt["features_receipt"]))
    require(receipt["status"] == "rate_package_verified" and feature["status"] == "verified"
            and feature["first_events_only"] and feature["weights_unchanged"]
            and feature["task"] == task and not feature["held_outcomes_read"],
            "Need the verified original first-event and native Hz data")
    with np.load(checked(feature["features"]), allow_pickle=False) as data:
        chosen = np.isin(data["index"], config["screen"])
        counts, ids = data["reference_coarse"][chosen], data["index"][chosen]
    require(len(ids) == len(set(ids.tolist())) == len(config["screen"])
            and set(ids.tolist()) == set(config["screen"]) and counts.shape == (len(ids), 30, 400, 9),
            "Coverage or regional layout changed on the original screen")
    with np.load(checked(receipt["rates"]), allow_pickle=False) as data:
        selected = np.searchsorted(data["index"], ids)
        np.testing.assert_array_equal(data["index"][selected], ids)
        np.testing.assert_array_equal(data["tick_edges"], TICKS)
        reference = data["reference_hz"][selected]

    def convert(weighted):
        return rates(evaluate(config["model"], weighted), config["gain"], config["contrast"])

    np.testing.assert_allclose(convert(counts), reference, atol=1e-9, rtol=0.)
    blank = np.zeros_like(counts[:1])
    require(not convert(blank).any(), "Blank additional drive changed")
    spatial = np.stack([convert(counts * mask) for mask in spatial_masks()])
    mean_hz = spatial.mean(axis=0)
    uniform = convert(counts * (5. / 6.))
    rates_by_arm = dict(reference=reference[None], spatial=spatial, equal_expected_event_weight=uniform[None],
                        deterministic_mean_hz=mean_hz[None])
    timing = {r["index"]: r["reference_decision_tick"] for r in receipt["per_image_timing"]}
    rows = [config["rows"][index] for index in ids]
    true = np.asarray([r["label"] for r in rows])
    noise = np.asarray([r["noise_level"] for r in rows])
    ticks = np.asarray([timing[index] or TICKS[-1] for index in ids])
    unique = np.asarray([timing[index] is not None for index in ids])
    scopes = [(name, TICKS[0] + 10*ms, np.ones(len(ids), dtype=bool)) for name, ms in SCOPES]
    scopes.append(("up_to_unique_reference_commitment", ticks, unique))
    by_scope = {}
    for name, stop, include in scopes:
        arms = {}
        for arm, hz in rates_by_arm.items():
            dose = integrate(hz, TICKS, stop)
            active = dose[:, include]
            easy = include & (noise <= .74)
            focal = {}
            for label, rival in FOCAL[task]:
                selected = include & (noise == .92) & (true == label)
                cue = dose[:, selected]
                direction = f"{config['model'].classes[label]}_to_{config['model'].classes[rival]}"
                focal[direction] = dict(stimuli=int(selected.sum()), stimulus_by_scenario=int(cue.shape[0]*cue.shape[1]),
                    rival_strict_max=int(leads(cue, rival).sum()),
                    mean_target_minus_rival_expected_events=float((cue[..., label] - cue[..., rival]).mean()))
            easy_leads = sum(int(leads(dose[:, easy & (true == label)], label).sum()) for label in range(int(task[0])))
            arms[arm] = dict(focal=focal, mean_total_expected_events=float(active.sum(axis=-1).mean()),
                             easy_true_strict_max=easy_leads, easy_stimulus_by_scenario=int(easy.sum()*len(hz)))
        by_scope[name] = arms

    return dict(images=len(ids), source=rate_ref, feature=receipt["features_receipt"], blank_exact_zero=True,
                reference_rate_replay_tolerance_hz=1e-9, max_spatial_hz=float(spatial.max()), by_scope=by_scope)


def run(output):
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a fresh work-local mechanism receipt")
    start, cpu = perf_counter(), process_time()
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        tasks = {task: report(task) for task in TASKS}
    return save_new(output, dict(schema="goal48_spatial_attenuation_physical_exploration_v1",
        status="exploratory_mechanism_only", source=bind(__file__), panel=bind(OUT / "panel_01.json"),
        scope="Original Goal47 source_0 screen, six independent options for attenuation, no new human scoring",
        policy="Multiply first-event contribution by .5 in one of three rows or three columns of the fixed 3x3 "
               "grid. All other weights are 1. Identical mask across bins and channels. Pass through the same "
               "causal frozen connector and physical rate conversion. Compare unmodified rates, deterministic "
               "mean Hz across six arms, and uniform 5/6 first-event weighting. No image-wise renormalization.",
        dose="Expected additional events per selective Poisson neuron, computed by physical integration.",
        exploratory_before_registration=True, held_outcomes_read=False, human_outcomes_read=False,
        native_paths_added=0, human_fit_accepted=False, tasks=tasks,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
