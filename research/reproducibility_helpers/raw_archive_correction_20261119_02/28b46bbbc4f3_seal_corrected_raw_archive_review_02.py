"""Reconcile independently audited complete native outputs; no optimization."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
R = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
O = B / "output/filtered_wang_fit_20261118_01"
I = Path(str(O) + "_independent")
D = O / "best_raw_archive_corrected_figures_02"
OUT = O / "best_raw_archive_corrected_review_02"
TAG = "raw_archive_correction_20261119_02"


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


direct_path = O / "best_raw_archive_direct_bank_review_02/report.json"
missing_path = O / "best_raw_archive_missing_scores_01/verified_W0_candidate_proofs.json"
legacy_path = O / "best_raw_archive_other_families_01/other_family_conclusions.json"
legacy_proof_path = O / "best_raw_archive_legacy_candidate_proofs_01/proof.json"
direct, missing, legacy, legacy_proof = map(read, (direct_path, missing_path, legacy_path, legacy_proof_path))
plots, values = read(D / "report.json"), read(D / "plot_values.json")
assert direct["total_bank_files_checked"] == 290 and not direct["unresolved"]
assert direct["eligible_unique_full_current_protocol_endpoint_sets"] == 41
assert missing["status"] == "passed" and legacy_proof["status"] == "passed"
assert legacy["endpoint_census"]["read_or_hash_errors"] == 0
assert plots["both_raw_accuracy_MAEs_reproduce_independent_reviews"]
assert plots["maximum_mapping_replay_error"] < 1e-10
assert all(x["goal_remains_paused"] for x in (direct, missing, legacy, plots))

selected = {}
for task, accuracy in (("3class", .09818927368927369), ("4class", .08290383880825054)):
    actual = direct["minima"][task]["R1"]
    assert abs(actual["metrics"]["accuracy_mae"] - accuracy) < 1e-12
    spec = next(t for t in values["tasks"] if t["task"] == task)
    plotted_error = sum(abs(c["candidate"][0] - c["human_mean"][0]) for c in spec["cells"]) / len(spec["cells"]) / 100
    assert abs(plotted_error - accuracy) < 1e-12
    selected[task] = dict(actual, confidence_MAE=spec["confidence_MAE"],
                          selection="minimum registered accuracy/DT cost, within current physical protocol, R1 tier",
                          accepted=False, final_identity_locked=False)

OUT.mkdir(exist_ok=False)
flat = OUT / "all_current_protocol_raw_native_points.csv"
with flat.open("x", encoding="utf8", newline="") as stream:
    fields = ("task", "id", "repeats", "images", "accuracy_MAE_pp", "DT_MAE_ms", "J", "choice_JSD",
              "response_bias", "ties_fraction", "timeouts_fraction", "bank_sha256", "endpoints_sha256",
              "w_plus", "inhibition_scale", "tau_nmda_ms", "nmda_conductance_scale", "excitatory_tau_ms", "inhibitory_tau_ms")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in direct["rankings"]:
        m = row["metrics"]
        writer.writerow(dict(task=row["task"], id=row["id"], repeats=len(row["repeat_ids"]),
            images=row["raw_native_paths"] // len(row["repeat_ids"]), accuracy_MAE_pp=100*m["accuracy_mae"],
            DT_MAE_ms=1000*m["DT_mean_mae_s"], J=m["J"], choice_JSD=m["choice_jsd"],
            response_bias=m["max_response_bias"], ties_fraction=m["tie_fraction"], timeouts_fraction=m["timeout_fraction"],
            bank_sha256=row["bank"]["sha256"], endpoints_sha256=row["endpoints"]["sha256"],
            **{k:row["intrinsic_parameters"][k] for k in fields[-6:]}))

replicated = {}
for task in selected:
    candidates = [r for r in direct["rankings"] if r["task"] == task and len(r["repeat_ids"]) >= 3]
    optimum = min(r["metrics"]["J"] for r in candidates)
    replicated[task] = dict(minimum_current_registered_J=optimum,
        tied_points=[r for r in candidates if abs(r["metrics"]["J"]-optimum) < 1e-12],
        not_a_claim_of_three_independent_masterseeds=True, accepted=False)

old_global = legacy["best_legacy_single_head_raw_accuracy"]
assert abs(old_global["raw_accuracy_MAE"]-.050386798658857465) < 1e-12
assert old_global["timeouts"] == 41
summary = dict(schema="corrected_complete_native_archive_comparison_v2", recorded_at=datetime.now(timezone.utc).isoformat(),
    status="reviewed_measured_tradeoffs_no_accepted_final_fit",
    previous_global_best_claim_retracted=True,
    error_cause=["Filename-only inventory missed hash-named JSON scores inside scores directories.",
                 "History score pins were not dereferenced.",
                 "Nested review metrics without a root task were silently left unranked.",
                 "Individual full-image historical heads were not represented by the old OOF pipeline ranking."],
    repair="Reconstruct actual choices from SHA-bound endpoint banks, including each fixed historical head; preserve full declared repetition grids and explicit exclusions.",
    inputs=dict(current_direct_audit=pin(direct_path), hash_score_audit=pin(missing_path),
                older_families=pin(legacy_path), independent_legacy_proof=pin(legacy_proof_path)),
    current_protocol=dict(total_banks_checked=290, unique_complete_endpoint_sets=41, unresolved=0,
        all_121_standard_banks_explicitly_audited=True, full_images={"3class":540,"4class":720},
        policy="N3000/4000, 500ms sensory input, strict first25Hz; own fixed additive DT clock.",
        primary_registered_cost="max(accuracy_MAE / fixed_HH_accuracy_margin, DT_mean_MAE / fixed_HH_DT_margin)",
        confidence_outside_cost=True, selected_measured_R1=selected, repeated_results=replicated,
        R10_results={t:direct["minima"][t]["at_least_R10"] for t in selected}),
    global_lowest_raw_accuracy_legacy=old_global,
    global_raw_minimum_is_not_best_joint_fit=True,
    legacy_quartergain_rejection="41 omissions and worse choice distribution/bias than its same-head fullgain control; original TRAIN branch closed negative.",
    legacy_quartergain_has_no_fitted_confidence_observer=True,
    legacy_DT_clocks_and_costs_not_mixed_with_current_protocol=True,
    historical_replicated_K3_raw_accuracy=legacy["legacy_hosted_best_R3_K3"],
    no_single_model_dominates_accuracy_DT_confidence_and_choice_guards=True,
    no_model_passes_all_required_acceptance=True,
    attached_models=dict(
        K3j2=dict(accuracy_MAE_pp=10.757263107263108, sigmoid_C_MAE=10.08976280471297,
                  distinction="Worse raw accuracy but better confidence than selected tauE24 point."),
        W0j2=dict(accuracy_MAE_pp=8.637209277650452, sigmoid_C_MAE=5.7204331,
                  distinction="Better raw accuracy than previously displayed8.7761 point; repeatedR3 raw error8.4520pp.")),
    scope="Retrospective same-cohort comparison of complete, preserved, technically eligible actual native points, not a fresh independent test or a finally selected identity.",
    explicit_legacy_coverage_limits=legacy["exclusions_and_limits"],
    fixed_maps_not_refit=True, model_R1_SEM_not_invented=True,
    current_ranking_table=pin(flat), corrected_plots=pin(D/"report.json"),
    visual_QA="All3 corrected pooled/perclass PNGs inspected; per-panel Y includesall curves and humanSEM, no clipping.",
    no_new_fits=True, no_new_native_run=True, no_API=True, goal_remains_paused=True, accepted=False)
save(OUT / "review.json", summary)

reviewdir = R / "research/reviews" / TAG
sourcedir = R / "research/reproducibility_helpers" / TAG
reviewdir.mkdir(exist_ok=False)
sourcedir.mkdir(exist_ok=False)
entries = []


def archive(path, folder):
    source = pin(path)
    p = Path(path)
    destination = folder / (source["sha256"][:12] + "_" + p.stem[:48] + p.suffix)
    assert len(str(destination)) < 245
    if not destination.exists():
        shutil.copyfile(p, destination)
    assert pin(destination)["sha256"] == source["sha256"]
    entries.append(dict(source=source, archived=pin(destination)))


reports = [direct_path, missing_path, legacy_path, legacy_proof_path,
           O/"best_raw_archive_missing_scores_01/report.json", O/"best_raw_archive_direct_bank_review_01/report.json",
           D/"report.json", D/"plot_values.json", Path(str(D)+"_operational_01")/"runtime.json", OUT/"review.json", flat]
for p in reports:
    archive(p, reviewdir)
for record in (direct, missing, legacy_proof):
    archive(record["source"]["path"], sourcedir)
for p in (legacy["endpoint_audit"]["path"], legacy["schema121_overlap_audit"]["path"]):
    value = read(p)
    archive(p, reviewdir)
    if "source" in value:
        archive(value["source"]["path"], sourcedir)
for p in (I/"plot_corrected_raw_archive_accuracy_confidence_02.py", I/"best_raw_archive_corrected_plot_registration_02.json", Path(__file__)):
    archive(p, sourcedir)
for name in ("pooled_3class_4class", "3class_by_class", "4class_by_class"):
    for extension in (".png", ".svg"):
        archive(D/(name+extension), reviewdir)
previous_pointer = R/"research/BEST_MEASURED_RAW_WANG_DISPLAY_20261119.json"
archive(previous_pointer, reviewdir)
save(reviewdir/"byte_exact_manifest.json", dict(schema="corrected_raw_archive_preservation_v2", files=entries,
    no_individual_human_arrays_uploaded=True, no_raw_human_rows_uploaded=True, all_exact=True))

pointer = R/"research/BEST_MEASURED_RAW_WANG_DISPLAY_CORRECTED_20261119.json"
save(pointer, dict(schema="corrected_raw_native_archive_display_pointer_v2", status=summary["status"],
    previous_global_best_claim_retracted=True, current_lowest_measured_R1={t:dict(metrics=r["metrics"],
        intrinsic_parameters=r["intrinsic_parameters"], class_gain_spec=r["class_gain_spec"], bank=r["bank"],
        repeat_ids=r["repeat_ids"], accepted=False) for t,r in selected.items()},
    legacy_raw_accuracy_minimum=old_global, legacy_not_accepted=True,
    confidence_not_used_to_select_current_cost_minimum=True, no_global_confidence_winner_claimed=True,
    canonical_review=pin(OUT/"review.json"), ranking_table=pin(flat), preservation=pin(reviewdir/"byte_exact_manifest.json"),
    corrected_figures=pin(D/"report.json"), goal_remains_paused=True, accepted=False))
previous = read(previous_pointer)
previous["status"] = "superseded_incomplete_archive_scan"
previous["global_best_claim_valid"] = False
previous["correction"] = pin(pointer)
previous["historical_display_preserved"] = True
previous_pointer.write_text(json.dumps(previous,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
with (R/".gitattributes").open("ab") as stream:
    stream.write(("\nresearch/reviews/"+TAG+"/** -text -whitespace\n\nresearch/reproducibility_helpers/"+TAG+"/** -text -whitespace\n\nresearch/BEST_MEASURED_RAW_WANG_DISPLAY_CORRECTED_20261119.json -text\n").encode())
with (R/"research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt").open("ab") as stream:
    stream.write(("\n2026-11-19 | CORRECTION: previous all-archive minimum claim was incomplete. Hash-named score files/history pins and individual full-image historical heads were missed. Direct SHA-bound endpoint review now resolves all290 bank files,41full current-protocol endpoint sets,122explicitineligible/partial exclusions and137 separately auditedlegacy/protocol cases; no unresolvedcurrentbanks. Historical JSONL audit314references/310payloads/86completeviews,0read/hashfailures; incomplete groups remain excluded. Current registered accuracy/DT cost minima: K3tauE24R1 accuracy9.818927pp,J1.205693778; W0actualGP-R1 accuracy8.290384pp,J1.350653180. W0repeatedR3=8.452024pp,J1.376987288; W0nominalR10=8.686416pp,J1.415173900. HistoricalK4source1quartergain rawaccuracyminimum5.038680pp is retained as a NEGATIVE control:41/720timeouts, worsechoiceJSD/bias than its same-head fullgain control,0/5originalTRAINsourcegates,noquartergainconfidencefit. It is not promoted as a better overallfit. HistoricalK3R3rawminimum10.77695pp has a different physicalprotocol/observer and is not mixed into currentJ. No single measuredpoint wins everyendpoint; none accepted. Corrected pooled/perclass rawaccuracy+frozenconfidence plots reproduce nativeproofscores. Previous display/status superseded without deleting artifacts. No simulations,fits orAPI; GoalremainsPAUSED. All audit/plot CPUreceipts retained separately; priornativecosts unchanged.\n").encode())
zip_path = OUT/"corrected_archive_review_and_plots.zip"
with ZipFile(zip_path,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
    for p in [OUT/"review.json",flat,*[D/(name+".png") for name in ("pooled_3class_4class","3class_by_class","4class_by_class")]]:
        z.write(p,arcname=p.name)
print(json.dumps(dict(pointer=pin(pointer), canonical_review=pin(OUT/"review.json"),
    archive_entries=len(entries), ZIP=pin(zip_path), scopes=[".gitattributes",str(pointer.relative_to(R)),
    str(previous_pointer.relative_to(R)),"research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt",str(reviewdir.relative_to(R)),str(sourcedir.relative_to(R))])))
