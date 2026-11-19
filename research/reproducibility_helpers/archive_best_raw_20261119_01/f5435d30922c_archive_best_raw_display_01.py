"""Preserve only aggregate figures, public summaries and exact reproduction sources."""
from pathlib import Path
import hashlib
import json
import shutil
from datetime import datetime, timezone

B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
R = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
I = B / "output/filtered_wang_fit_20261118_01_independent"
O = B / "output/filtered_wang_fit_20261118_01"
D = O / "best_raw_archive_psychometric_confidence_01"
A = O / "best_raw_archive_audit_01"
TAG = "archive_best_raw_20261119_01"


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


report = json.loads((D / "report.json").read_bytes())
values = json.loads((D / "plot_values.json").read_bytes())
selection = json.loads((A / "single_identity_selection.json").read_bytes())
reg = json.loads((I / "best_raw_archive_plot_registration_01.json").read_bytes())
assert report["both_raw_accuracy_MAEs_reproduce_independent_reviews"]
assert report["maximum_mapping_replay_error"] < 1e-10
assert report["confidence_prediction_dual_implementation_checks"] == 3868
assert report["goal_remains_paused"] and report["no_new_fits"] and report["no_new_native_run"]
for task in values["tasks"]:
    t = task["task"]
    error = sum(abs(c["candidate"][0] - c["human_mean"][0]) for c in task["cells"]) / len(task["cells"]) / 100
    assert abs(error - selection["selected"][t]["accuracy_MAE"]) < 1e-12
    assert task["images"] == (540 if t == "3class" else 720)
assert all(axis["all_curves_and_human_SEM_included"] for axis in values["axis_limits"])

reviewdir = R / "research/reviews" / TAG
sourcedir = R / "research/reproducibility_helpers" / TAG
reviewdir.mkdir(exist_ok=False)
sourcedir.mkdir(exist_ok=False)
entries = []


def copy(path, folder):
    source = pin(path)
    original = Path(path)
    destination = folder / (source["sha256"][:12] + "_" + original.stem[:48] + original.suffix)
    assert len(str(destination)) < 245
    shutil.copyfile(original, destination)
    archived = pin(destination)
    assert archived["sha256"] == source["sha256"]
    entries.append(dict(source=source, archived=archived))


for path in (I / "scan_best_raw_archive_01.py", I / "prepare_best_raw_archive_display_01.py",
             I / "plot_best_raw_archive_accuracy_confidence_01.py", I / "best_raw_archive_plot_registration_01.json",
             Path(__file__)):
    copy(path, sourcedir)
for path in (D / "report.json", D / "plot_values.json", A / "single_identity_selection.json",
             A / "common_raw_accuracy_ranking.json",
             Path(str(D) + "_operational_01") / "runtime.json"):
    copy(path, reviewdir)
for task in reg["tasks"].values():
    copy(task["frozen_maps"]["path"], reviewdir)
for path in [D / (name + suffix) for name in ("pooled_3class_4class", "3class_by_class", "4class_by_class") for suffix in (".png", ".svg")]:
    copy(path, reviewdir)
costs = dict(schema="archive_best_raw_plot_actual_costs_v1", new_neural_runs=0, new_fits=0,
             plotting_CPU_seconds=report["process_CPU_seconds"], plotting_wall_seconds=report["wall_seconds"],
             prior_native_cost_ancestry_unchanged_not_summed_again=True,
             filesystem_census_not_a_fitter_and_no_budget_charge_invented=True)
save(reviewdir / "actual_plot_costs.json", costs)
manifest = dict(schema="byte_exact_aggregate_figure_preservation_v1", files=entries,
                all_exact=True, raw_human_rows_uploaded=False, individual_subject_arrays_uploaded=False)
save(reviewdir / "byte_exact_manifest.json", manifest)
public = dict(schema="best_measured_single_identity_raw_Wang_display_review_v1",
    recorded_at=datetime.now(timezone.utc).isoformat(), status="display_only_not_accepted_final_fit",
    selection=selection["selected"], selection_policy=pin(A / "single_identity_selection.json"),
    report=pin(D / "report.json"), aggregate_numeric_values=pin(D / "plot_values.json"),
    archive_scope=dict(censused_JSON_paths=14613, unique_JSON_payloads=10959, native_bank_summaries=290,
        distinct_complete_single_identity_raw_choice_curves=selection["complete_single_identity_raw_curve_groups"],
        fold_specific_pipelines_kept_separate=True, lower_posthoc_choice_decoder_errors_excluded=True),
    selection_criterion="Minimum equal-cell raw accuracy MAE on the same filtered humans, not a claim of the best confidence or accepted joint fit.",
    confidence=dict(maps_frozen=True, refits=0, primary="previous sigmoid", control="previous histogram",
        not_used_for_ranking=True, K3_map_is_exploratory_transfer_to_a_changed_head=True),
    coverage=dict(choice_images={"3class":540,"4class":720}, C1_images={"3class":418,"4class":558}, actual_repeats_per_selected_identity=1),
    model_SEM_from_R1_claimed=False, human_bars="SEM across 20 subjects; pooled within person first",
    visual_QA="All three main PNGs inspected; labels legible, no clipping, independent per-panel Y ranges include all curves and human SEM.",
    checked_predictions=3868, maximum_mapping_replay_error=report["maximum_mapping_replay_error"],
    cost_ledger=pin(reviewdir / "actual_plot_costs.json"), archive=pin(reviewdir / "byte_exact_manifest.json"),
    figures=report["main_plots"], download_zip=report["download_zip"], no_new_fits=True, no_new_GPU_runs=True,
    no_API_calls=True, final_identity_locked=False, accepted=False, goal_remains_paused=True)
pointer = R / "research/BEST_MEASURED_RAW_WANG_DISPLAY_20261119.json"
save(pointer, public)
attributes = R / ".gitattributes"
with attributes.open("ab") as stream:
    stream.write(("\nresearch/reviews/" + TAG + "/** -text -whitespace\n\nresearch/reproducibility_helpers/" + TAG + "/** -text -whitespace\n\nresearch/BEST_MEASURED_RAW_WANG_DISPLAY_20261119.json -text\n").encode())
changelog = R / "research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt"
with changelog.open("ab") as stream:
    stream.write(("\n2026-11-19 | Requested all-archive raw-Wang retrospective display. Censused 14,613 JSON paths / 10,959 unique payloads and 290 native-bank summaries; 70 complete single-identity raw-choice curve groups met the common comparison requirements. Fold-specific OOF pipelines, partial trials and trained probabilistic choice decoders remain separately catalogued. Minimum equal class/noise raw accuracy MAE on unchanged filtered humans: K3 shared half-head/tauE24 R1 9.818927pp; W0 nominal-NMDA/Cow-Pear-scaled R1 8.776098pp. W0 choices equal archived nominal R0, so no isolated new scaling benefit is claimed. Both selected points fail some choice guards and neither is an accepted/final fit. Pooled/per-class accuracy and frozen sigmoid/histogram confidence exported with independent Y ranges and human20-personSEM; no R1 modelSEM. Replayed3868 gap mappings (maximum difference1.42e-14); both raw errors match independent native reviews. No new observer fit, family selection, simulation or API call. Plotting charged8.0625 CPU seconds; all native cost ancestry retained. Goal stays PAUSED. Aggregate plots/data and pinned reproduction sources archived byte-exactly.\n").encode())
print(json.dumps(dict(public=pin(pointer), exact_archived_files=len(entries), archive=pin(reviewdir / "byte_exact_manifest.json"),
                      scopes=[".gitattributes", "research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt", str(pointer.relative_to(R)),
                              str(reviewdir.relative_to(R)), str(sourcedir.relative_to(R))])))
