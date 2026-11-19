"""Freeze the requested retrospective display; never select a future final model."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
I = B / "output/filtered_wang_fit_20261118_01_independent"
O = B / "output/filtered_wang_fit_20261118_01"
A = O / "best_raw_archive_audit_01"


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


ranking = json.loads((A / "common_raw_accuracy_ranking.json").read_bytes())
fixed = [r for r in ranking["ranking"] if r["kind"] == "native_conditions"]
for task, expected in (("3class", .09818927368927369), ("4class", .08776098166539341)):
    assert abs(min(r["raw_accuracy_MAE_same_filtered_humans"] for r in fixed if r["task"] == task) - expected) < 1e-12

selection = dict(schema="retrospective_best_complete_single_identity_raw_Wang_display_policy_v1",
    recorded_at=datetime.now(timezone.utc).isoformat(), inventory=pin(A / "candidate_files.json"),
    summary_inventory=pin(A / "unique_files.json"), common_curve_ranking=pin(A / "common_raw_accuracy_ranking.json"),
    inventory_unique_JSON_payloads=10959, native_bank_summaries=290,
    complete_single_identity_raw_curve_groups=len(fixed),
    primary_rule="Lowest mean absolute raw Wang accuracy error over all class-by-noise cells, against the same DT3+C1 choice data, among complete single-identity native measurements.",
    confidence_not_used_for_ranking=True, confidence_maps_not_refit_or_selected=True,
    fold_specific_pipelines_catalogued_separately_not_called_one_final_identity=True,
    all_available_repeat_counts_retained_in_inventory=True,
    no_slice_of_a_favorable_repeat_from_R10_called_a_new_model=True,
    R1_minimum_is_exploratory_not_confirmatory=True,
    historical_joint_costs_with_different_endpoints_not_compared=True,
    best_raw_accuracy_is_not_best_on_every_endpoint=True,
    selected=dict(
        **{"3class": dict(label="Shared half-rank-one connector + class gains + tauE24ms", neurons=3000,
             repeat_ids=[0], accuracy_MAE=.09818927368927369, J=1.205693777724774,
             working_reference_accuracy_MAE=.10664670514670514, all_five_guards_passed=False),
           "4class": dict(label="W0 nominal NMDA + small shared Cow/Pear gains", neurons=4000,
             repeat_ids=[0], accuracy_MAE=.08776098166539341, J=1.4297848041214276,
             working_reference_accuracy_MAE=.09216177531618708, all_five_guards_passed=False,
             raw_choices_identical_to_archived_nominal_repeat0=True,
             class_gain_specific_raw_choice_benefit_demonstrated=False)}),
    fixed_native_ranking=fixed,
    no_new_fits=True, no_API=True, no_new_native_run=True, accepted=False, goal_remains_paused=True)
save(A / "single_identity_selection.json", selection)

template = (I / "plot_latest_native_accuracy_confidence_01.py").read_text(encoding="utf8")
changes = {
    '"""Requested pooled/per-class accuracy and fixed-map confidence; no new fitting."""':
    '"""Requested archive-best single-identity raw choices and fixed confidence; no new fitting."""',
    "bank=checked(review['verified_bank']);target=checked(bank['target']);k=len(target['classes']);n=target['images']":
    "bank=checked(spec['native_bank']);assert review['verified_bank']['sha256']==spec['native_bank']['sha256'];target=checked(spec['target']);k=len(target['classes']);n=target['images']",
    "records={r['role']:r for r in bank['records']};assert set(records)=={'reference','candidate'}":
    "records={role:bank['records'][index] for role,index in spec['record_indices'].items()};assert set(records)=={'reference','candidate'}",
    "scores=review['independent_stdlib_scores'] if task=='4class' else {r:review[r] for r in rows}":
    "scores={role:checked(receipt) for role,receipt in spec['scores'].items()}",
    "color='#d47415'": "color='#008b91'",
    "label='Latest measured test'": "label='Lowest measured raw accuracy error (R1)'",
    "'Human, reference and latest measured Wang output'": "'Archive-best measured raw Wang accuracy | one identity per task'",
    "'Accuracy: all 540 / 720 images. Confidence: fixed C1 masks (418 / 558 images); undefined native choices have no confidence.":
    "'Accuracy: all 540 / 720 images. Confidence: fixed C1 masks (418 / 558 images); undefined native choices have no confidence.",
    "Both previous reference-only maps are applied unchanged: no new calibration, family selection or fitted choice decoder.":
    "Both prior confidence maps are frozen: sigmoid primary, histogram control. Raw choices have no trained choice decoder.",
    "Human bars: SEM across20people. Native: R1, no repeat SEM. Each panel uses its own Y range. Same-cohort exploratory comparison.":
    "Human bars: SEM across20people. Wang: R1, no repeat SEM. Lowest measured accuracy error; choice guards still fail. Same-cohort exploratory.",
    "'requested_latest_native_psychometric_confidence_values_v1'": "'archive_best_raw_native_psychometric_confidence_values_v1'",
    "'requested_latest_native_psychometric_confidence_display_v1'": "'archive_best_raw_native_psychometric_confidence_display_v1'",
    "numeric=pin(out/'plot_values.json'),main_plots=main":
    "archive_audit=reg['archive_selection'],numeric=pin(out/'plot_values.json'),main_plots=main",
}
for old, new in changes.items():
    assert old in template, old
    template = template.replace(old, new)
source = I / "plot_best_raw_archive_accuracy_confidence_01.py"
with source.open("x", encoding="utf8", newline="\n") as stream:
    stream.write(template)

previous = json.loads((B / "work/W0_CowRest_feature_01/requested_latest_psychometric_confidence_registration_01.json").read_bytes())
reg = {key: previous[key] for key in ("launcher", "lifecycle", "numerical_python", "coordination_root",
    "local_readonly_diagnostic_only", "worker_acquires_numerical_slot", "maximum_global_single_thread_workers",
    "threads_per_worker", "worker_watchdog_seconds")}
reg.update(schema="requested_archive_best_raw_native_display_registration_v1", source=pin(source),
    output=str(O / "best_raw_archive_psychometric_confidence_01"), archive_selection=pin(A / "single_identity_selection.json"),
    goal_remains_paused=True, reference_and_candidate_confidence_refits=0, new_family_selection=False, accepted=False)
reg["tasks"] = {}
for task, sub, review in (
    ("3class", "K3_half_tau24_collector_recovery_02/native_review_01", "K3_half_tau24_independent_review_02/report.json"),
    ("4class", "W0_native_feedback_finalizer_02/native_review_01", "W0_native_feedback_independent_native_review_01/report.json")):
    reg["tasks"][task] = dict(
        native_review=pin(O / review), native_bank=pin(O / sub / "verified_bank.json"), target=pin(O / task / "target.json"),
        record_indices=dict(reference=0, candidate=1),
        scores={role: pin(O / sub / (role + "_score.json")) for role in ("reference", "candidate")},
        frozen_maps=previous["tasks"][task]["frozen_maps"],
        model_label=selection["selected"][task]["label"])
    checked_bank = json.loads((O / sub / "verified_bank.json").read_bytes())
    for record in checked_bank["records"]:
        reg.setdefault("pins", []).append(record["endpoints"])
        reg["pins"].append(record["native_validation"])
for task, spec in reg["tasks"].items():
    reg["pins"] += [spec[key] for key in ("native_review", "native_bank", "target", "frozen_maps")]
    reg["pins"] += list(spec["scores"].values())
    target = json.loads(Path(spec["target"]["path"]).read_bytes())
    reg["pins"].append(target["input_pins"]["dataset"])
reg["pins"] += [reg["archive_selection"], pin(A / "common_raw_accuracy_ranking.json")]
for receipt in reg["pins"]:
    assert pin(receipt["path"])["sha256"] == receipt["sha256"]
registration = I / "best_raw_archive_plot_registration_01.json"
save(registration, reg)
print(json.dumps(dict(source=pin(source), registration=pin(registration), complete_single_identity_raw_curves=len(fixed))))
