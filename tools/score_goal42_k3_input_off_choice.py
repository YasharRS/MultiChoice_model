"""Score only the fixed exact t11 1050 ms expected-dose choice on original K3 TRAIN."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from tools import audit_goal42_k3_input_accumulation as source
from tools import build_goal41_k3_context_registry as archive
from tools import score_goal38_descriptive_native as original
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


TRIGGER = source.trigger
SCHEMA = "goal42_K3_t11_input_off_original_ownTRAIN_choice_v1"
DOSE = TRIGGER.OUT / "k3_input_accumulation_01.json"
DOSE_SHA = "e2df4970d167b2c5bcc60314c84584b4ab4f29ceb5ce5738ff1b60918394ccd6"
CLOCK = "input_off_1050_ms"
POLICY = dict(
    scope="The exact source_0 ownTRAIN R0, 420 images, equal 15 class/noise cells, 8,400 observed choices.",
    arms=("archived t11 native R0", "archived deterministic input-off 1050 ms dose argmax",
          "original ownTRAIN noise-only response map"),
    scoring="Original equal-cell mean squared base-2 Jensen-Shannon distance, accuracy MAE, "
            "maximum absolute pooled option-share bias, separate tie and no-response fractions.",
    timing="Only input-off. No other clock, stochastic counter bound, time, or confidence scores.",
    eligibility="Counts and weighting must independently reproduce exact original t11 scores and "
                "the archived no-image map. No fitting, held scoring, or model selection.",
)


def refs():
    owned = TRIGGER.fixed_ref(TRIGGER.R0, TRIGGER.R0_SHA)
    old = read(checked(owned))
    return dict(dose=TRIGGER.fixed_ref(DOSE, DOSE_SHA), exact_t11=owned,
                targets=old["plan"], noimage=TRIGGER.fixed_ref(archive.NOIMAGE, archive.PINNED[archive.NOIMAGE]))


def sources():
    return [bind(p) for p in (Path(__file__), Path(source.__file__), Path(original.__file__))]


def register(output):
    return save_new(TRIGGER.output_path(output), dict(
        schema=SCHEMA, status="fixed_input_off_choice_scoring_locked", recorded_at=now(),
        policy=POLICY, sources=sources(), inputs=refs(),
        aggregate_counts_parsed=False, raw_subject_rows_allowed=False, held_outcomes_allowed=False,
    ))


def run(registration, sha256, output):
    cpu, wall = process_time(), perf_counter()
    output = TRIGGER.output_path(output)
    lock_ref = TRIGGER.fixed_ref(registration, sha256)
    lock = read(checked(lock_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "fixed_input_off_choice_scoring_locked"
            and lock["policy"] == {**POLICY, "arms":list(POLICY["arms"])}
            and lock["sources"] == sources() and lock["inputs"] == refs(), "Scoring registration changed")
    inputs = lock["inputs"]
    dose = read(checked(inputs["dose"]))
    baseline = read(checked(inputs["exact_t11"]))
    owned = read(checked(inputs["targets"]))
    null = read(checked(inputs["noimage"]))
    scope = null["tasks"]["3class"]["contexts"]["source_0"]
    require(dose["status"] == "verified_fixed_input_comparators_descriptive" and
            not dose["held_outcomes_opened"] and not dose["human_rows_opened"] and
            not baseline["held_human_outcomes_read"] and not owned["held_human_outcomes_read"] and
            null["protocol"] == owned["protocol"] and not null["held_behavior_scored"] and
            scope["ownTRAIN_signature"] == owned["ownTRAIN_signature"] and
            scope["train_rows"] == owned["archived_human_TRAIN_rows_represented"] == 8400,
            "Exact ownTRAIN aggregate provenance changed")
    metrics = read(checked(owned["exact_t11_objective"]))["choice_metrics"]["candidate"]
    native = {r["index"]:r for r in baseline["per_path_attainable_ticks"]}
    rows = {r["index"]:r for r in dose["paths"]}
    require(set(native) == set(rows) and len(rows) == 420, "Original 420 stimuli differ")
    groups = sorted({(r["noise"],r["label"]) for r in rows.values()})
    targets = {(r["noise"],r["label"]):r["counts"] for r in owned["targets"]}
    require(set(groups) == set(targets) and len(groups) == 15, "Original 15 balanced cells differ")
    h, model, simple = (np.zeros((15,5), dtype=float) for _ in range(3))
    for i,(noise,label) in enumerate(groups):
        h[i] = [*targets[(noise,label)][:3],0,targets[(noise,label)][-1]]
    for idx,row in rows.items():
        ref = native[idx]
        require((row["label"], row["noise"], row["native_choice"]) ==
                (ref["label"], ref["noise"], ref["original_choice"] if ref["original_choice"] >= 0 else 4)
                and row[CLOCK]["choice"] in range(5), "Dose/choice alignment changed")
        i = groups.index((row["noise"],row["label"]))
        model[i,row["native_choice"]] += 1
        simple[i,row[CLOCK]["choice"]] += 1
    require(np.all(h.sum(1) == 560) and np.all(model.sum(1) == 28) and np.all(simple.sum(1) == 28),
            "Original equal-cell weights changed")
    target = SimpleNamespace(matrix=h/560., groups=groups, k=3)
    maps = {row["noise"]:row["response"] for row in scope["noise_map"]}
    null_matrix = np.array([maps[n] for n,_ in groups])
    expected_null = np.array([target.matrix[[j for j,g in enumerate(groups) if g[0] == n]].mean(0)
                              for n,_ in groups])
    np.testing.assert_allclose(null_matrix, expected_null, rtol=0., atol=1e-12)
    scores = {name:original.choice_only(target, matrix) for name,matrix in
              (("native_t11",model/28.),("dose_1050",simple/28.),("no_image",null_matrix))}
    protected = scores["native_t11"]
    for name,value in protected.items():
        np.testing.assert_allclose(value, metrics[name], rtol=0., atol=1e-12)
    margins = owned["locked_original_margins"]
    return save_new(output, dict(
        schema=SCHEMA, status="verified_descriptive_original_ownTRAIN_choice_comparison", recorded_at=now(),
        registration=lock_ref, original_t11_scores_reproduced=True, original_noimage_probabilities_reproduced=True,
        scores=scores, original_choice_margins={k:margins[k] for k in ("choice_jsd","accuracy")},
        within_margins={name:dict(choice_jsd=m["choice_jsd"] <= margins["choice_jsd"],
                                  accuracy=m["accuracy_mae"] <= margins["accuracy"]) for name,m in scores.items()},
        cells=[dict(noise=noise, label=label, human_counts=h[i].astype(int).tolist(),
                    native_t11_counts=model[i].astype(int).tolist(), dose_counts=simple[i].astype(int).tolist(),
                    no_image_probabilities=null_matrix[i].tolist()) for i,(noise,label) in enumerate(groups)],
        raw_subject_rows_opened=False, held_outcomes_opened=False, new_fits=0, new_native_paths=0,
        model_promoted=False, human_fit_accepted=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    stage.add_parser("register").add_argument("--output", type=Path, required=True)
    assay = stage.add_parser("run")
    assay.add_argument("--registration", type=Path, required=True)
    assay.add_argument("--sha256", required=True)
    assay.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    method = args.pop("stage")
    print((register if method == "register" else run)(**args))
