"""Review the locked four-class R10 run. Existing seals are always read-only.

Use --check-only to assess before delivery. The policy owns the primary decision
and optional confidence-bound label. Unexplained native changes require a
documented review, not a new cutoff. For a new run the receipt, if needed, is
qa_final/native_guard_review.json with these fields:
  independent_native_audit_sha256, human_and_neural_uncertainty_sha256
  (hashes of independent_raw_and_endpoint_audit.json and uncertainty_policy_review.json),
  reviewer, reviewed_at_utc, passed (boolean), explanations (metric -> text).
A receipt must address each unexplained increase; it cannot waive coverage,
technical failures, missing evidence, or either primary error limit.
"""
from pathlib import Path
from hashlib import sha256,file_digest
from datetime import datetime,timezone
import argparse
import math
import csv
import json
import shutil
import sys
import os
import zipfile

SOURCE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MADM_ROOT", SOURCE_ROOT)).resolve()
HERE = ROOT / "work" / Path(__file__).resolve().parent.name
OUT=ROOT/'output/unit_wang_4class_R10_20261122_01'
DATA=OUT/'yasharrs_v1/extracted';QA=HERE/'qa_final'
REPO = Path(os.environ.get("MADM_POLICY_ROOT", ROOT.parent / "Multi Alternative Decision-Making/Multichoice_goal38_restart")).resolve()
sys.path.insert(0, str(SOURCE_ROOT))
from behavioral.research.active_filtered_fit_policy import load_current_policy,assess_verified_task


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def digest(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def pin(p):return dict(path=str(Path(p).resolve()),sha256=digest(p),bytes=Path(p).stat().st_size)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_repeats(rows, flag):
    ids = [row["repeat"] for row in rows]
    require(all(type(i) is int for i in ids) and sorted(ids) == list(range(10)),
            "Expected each actual repeat exactly once")
    require(all(row[flag] is True for row in rows), f"Failed repeat check: {flag}")


def review_guards(guard, timeout, pins, review=None):
    """Review changes without imposing pointwise non-increase or a new CI gate.

    A documented explanation may resolve a worsening, never a technical failure.
    Bind it to both the independent audit and the actual uncertainty report.
    """
    require(timeout["each_R10_response_at_least95pct"] is True, "Response coverage failed")
    require(timeout["new_noninferiority_threshold_created"] is False, "Unexpected new threshold")
    increases = []
    for name in ("choice_JSD_bits", "max_response_bias", "tie_fraction", "timeout_fraction"):
        row = guard[name]
        prior, fresh, delta = (row[key] for key in ("previous_R3", "fresh_R10", "difference"))
        require(0 <= prior <= 1 and 0 <= fresh <= 1 and
                math.isclose(fresh - prior, delta, abs_tol=1e-12), f"Inconsistent {name}")
        if delta > 0:
            increases.append(name)

    lo, hi = timeout["independent_bootstrap_delta_percentile95_pp"]
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "Invalid timeout interval")
    require((lo <= 0 <= hi) is timeout["delta_interval_contains_zero"], "Inconsistent timeout interval")
    require(math.isclose(guard["timeout_fraction"]["difference"] * 100,
                         timeout["observed_increase_percentage_points"], abs_tol=1e-10),
            "Inconsistent timeout change")
    # Retain the existing uncertainty review for the documented timeout variation.
    explanations = {}
    if "timeout_fraction" in increases and lo <= 0 <= hi and timeout.get("interpretation", "").strip():
        explanations["timeout_fraction"] = timeout["interpretation"]
    if review is not None:
        for key in ("independent_native_audit", "human_and_neural_uncertainty"):
            require(review[key + "_sha256"] == pins[key]["sha256"], "Guard review belongs to another run")
        require(review["reviewer"].strip() and review["reviewed_at_utc"].strip(), "Missing reviewer or date")
        require(review["passed"] is True, "Native guard review did not pass")
        for name in increases:
            note = review["explanations"].get(name, "")
            if isinstance(note, str) and note.strip():
                explanations[name] = note
    missing = sorted(set(increases) - explanations.keys())
    return dict(guard_comparison=guard, timeout_variation=timeout, increases=increases,
                explanations=explanations, pending_review=missing, documented_review=review,
                conclusion=("Unexplained increases require review: " + ", ".join(missing) if missing else
                            "Changes reviewed. No equivalence or noninferiority claim."))


def assess_review(policy, evidence, guard, timeout, review=None):
    diagnostics = review_guards(guard, timeout, evidence["source_pins"], review)
    checked = dict(evidence, guards_passed=evidence["guards_passed"] is True and
                   not diagnostics["pending_review"])
    assessment = assess_verified_task(policy, "4class", checked)
    accepted = assessment["descriptive_fit_acceptable"]
    strong = assessment["strong_statistical_support"]
    return dict(descriptive_fourclass_final_fit_accepted=accepted,
                optional_strong_statistical_support=strong,
                acceptance_label=("descriptive_acceptable_fit_same_cohort" if accepted else
                                  "not_accepted"),
                support_label=("strong_statistical_support_for_registered_margins" if strong else
                               "strong_statistical_support_not_established"),
                evidence=checked, policy_task_assessment=assessment, guard_review=diagnostics)


def persian_summary(final):
    support = "برقرار است" if final["optional_strong_statistical_support"] else "احراز نشد"
    lines = ["پذیرش توصیفی چهارگزینه‌ای روی همان نمونه و تصاویر ثابت",
             f"پشتیبانی آماری قوی اختیاری {support}."]
    for item in final["endpoints"]:
        result = "در محدوده" if item["within_bound"] else "بالاتر از حد"
        lines.append(f'{item["endpoint"]} ({item["unit"]})  {item["fresh_R10_MAE"]:.6f}، '
                     f'حد {item["registered_bound"]:.6f}، {result}')
    lines.append(f'پاسخ معتبر {final["response_fraction"]:.2%}، پوشش C1 برابر {final["confidence_C1_coverage"]:.2%}')
    lines.append("این گزارش فقط تکلیف چهارگزینه‌ای را ارزیابی می‌کند.")
    return "\n".join(lines) + "\n"


def prepare_review(*, assessment_only=False):
    policy=load_current_policy(REPO)
    raw=read(QA/'independent_raw_and_endpoint_audit.json')
    replay=read(QA/'full_fixed_R10_redecode_review.json')
    unc=read(QA/'uncertainty_policy_review.json')
    source=read(DATA/'summary.json');report=read(DATA/'r10_4class/pooled/report.json')
    mpath=DATA/'native_engine/all720_fresh_final_R10/prelocked_fourclass_R10/dataset_manifest.json'
    manifest=read(mpath);protocol=read(HERE/'protocol.json')
    require(manifest['status'] == 'complete_verified' and manifest['task'] == '4class',
            "Expected complete verified four-class manifest")
    require(raw['status']=='passed_independent_identity_raw_reader_endpoint_audit', "Independent native audit missing")
    require(replay['status']=='passed_full_R10_fixed_offline_redecode' and replay['semantic_summary_matches'], "Fixed R10 replay failed")
    require(all(raw[k] is True for k in ['all_source_reference_code_policy_hashes_verified','prelock_before_native_verified',
        'all60_raw_hashes_and_runtime_seeds_verified','independent_raw_decoder_verified_all7200_decisions',
        'independent_raw_confidence_verified_all7200_paths','all_repeat_technical_guards_pass']), "Native proof or technical guards incomplete")
    require(raw['actual_repeats']==10 and raw['images']==720 and raw['actual_native_trials']==7200, "Wrong trial dimensions")
    require(manifest['repeat_ids']==list(range(10)) and manifest['image_indices']==list(range(720)), "Incorrect repeat or image coverage")
    require(len(manifest['batches'])==60 and len({(r['repeat'],r['batch']) for r in manifest['batches']})==60, "Incomplete or duplicate native batches")
    require(source['identity']['protocol_sha256']==digest(HERE/'protocol.json')==raw['protocol_sha256'], "Protocol identity mismatch")
    require(digest(DATA/'payload/protocol.json')==raw['protocol_sha256'], "Payload protocol changed")
    require(source['dataset_manifest_sha256']==digest(mpath), "Dataset manifest changed")
    require(source['readout']==protocol['readout']==raw['readout'], "Locked readout changed")
    require(policy['policy_pin']['sha256']==unc['policy_sha256']==protocol['policy']['goal_sha256'], "Policy mismatch")
    for path, expected in unc['source_pins'].items():
        require(digest(path) == expected, f'Pinned uncertainty input changed: {path}')
    require(digest(unc['resampling_arrays']['path'])==unc['resampling_arrays']['sha256'], "Resampling arrays changed")
    human_auth=unc['human_aggregate_independent_CSV_authentication']
    require(human_auth['exact_subject_count_correct_DT_sum_reconstruction'] and digest(human_auth['csv_path'])==human_auth['csv_sha256'], "Human target verification failed")
    require(unc['includes_human_sampling'] and unc['includes_actual_neural_repeats'] and unc['mandatory_uncertainty_report_available'], "Mandatory uncertainty evidence missing")
    check_repeats(report['per_repeat_metrics'], 'eligible')
    check_repeats(report['selected']['per_repeat_controls'], 'eligible')
    check_repeats(raw['controls'], 'controls_pass')
    check_repeats(raw['per_repeat'], 'technical_pass')
    for row in raw['per_repeat']:
        require(.95 <= row['response_fraction'] <= 1 and .95 <= row['confidence_C1_coverage'] <= 1
                and row['pre_stimulus_crossings'] == 0, "Invalid R10 technical coverage")
    guard=raw['guard_comparison_to_training_R3']
    timeout=unc['timeout_R3_to_R10_noise_review']
    require(digest(timeout['R3_source']) == timeout['R3_source_sha256'], "R3 source changed")
    require(timeout['same_locked_readout'] is True and timeout['seeds_disjoint'] is True,
            "Unverified R3 comparison")
    combined=unc['intervals']['combined_independent_human_and_neural']
    metrics = raw['pooled_metrics_independently_recomputed']
    for name, comparison in guard.items():
        require(math.isclose(metrics[name], comparison['fresh_R10'], abs_tol=1e-12),
                f"Guard mismatch: {name}")
    for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points'):
        require(math.isclose(metrics[key], source['evaluation'][key], abs_tol=2e-12),
                f"Endpoint mismatch: {key}")
    for name, key in [('choice_MAE_pp', 'accuracy_MAE_pp'), ('DT_MAE_ms', 'DT_MAE_ms')]:
        require(math.isclose(combined[name]['point'], metrics[key], abs_tol=2e-12),
                f"Uncertainty point mismatch: {name}")
    identity=sha256(json.dumps(dict(protocol_sha256=raw['protocol_sha256'],native_dataset_identity_sha256=manifest['dataset_identity_sha256']),sort_keys=True).encode()).hexdigest()
    evidence=dict(verified_native_proof=True,repeat_ids=list(range(10)),complete_coverage=True,images=720,
        final_identity_sha256=identity,guards_passed=True,uncertainty_reported=True,
        metrics=dict(accuracy_mae=raw['pooled_metrics_independently_recomputed']['accuracy_MAE_pp']/100,
                     DT_mean_mae_s=raw['pooled_metrics_independently_recomputed']['DT_MAE_ms']/1000),
        upper_one_sided_95=dict(accuracy_mae=combined['choice_MAE_pp']['one_sided95_upper']/100,
                               DT_mean_mae_s=combined['DT_MAE_ms']['one_sided95_upper']/1000),
        source_pins=dict(protocol=pin(HERE/'protocol.json'),native_manifest=pin(mpath),
            independent_native_audit=pin(QA/'independent_raw_and_endpoint_audit.json'),
            complete_fixed_redecode=pin(QA/'full_fixed_R10_redecode_review.json'),
            human_and_neural_uncertainty=pin(QA/'uncertainty_policy_review.json')))
    review_path = QA/'native_guard_review.json'
    review = read(review_path) if review_path.exists() else None
    decision = assess_review(policy, evidence, guard, timeout, review)
    if assessment_only or not decision['descriptive_fourclass_final_fit_accepted']:
        return decision
    figures=read(OUT/'figures/figure_manifest.json')
    require(Path(figures['scientific_source_report']['path']).resolve() ==
            (DATA/'r10_4class/pooled/report.json').resolve(), "Unrelated figure source")
    require(figures['status']=='passed', "Figure manifest failed")
    fqa=read(QA/'figures/independent_figure_QA.json')
    require(fqa['status']=='passed' and fqa.get('visual_inspection_complete') is True,
            "Existing visual inspection receipt required for delivery")
    for item in [figures['scientific_source_report'], figures['scientific_arrays'], *figures['files'].values()]:
        require(digest(item['path']) == item['sha256'], "Figure or report changed")
    download=read(OUT/'yasharrs_v1/download_receipt.json')
    before=read(ROOT/'output/unit_local_joint_refit_20261121_01/4class/joint/summary.json')
    endpoints=[]
    for key,label,unit,bound in [('accuracy_MAE_pp','choice','percentage_points',protocol['policy']['choice_MAE_pp_max']),
        ('DT_MAE_ms','DT','ms',protocol['policy']['DT_MAE_ms_max']),
        ('confidence_MAE_points','confidence','points_0_100',protocol['policy']['confidence_MAE_points_target'])]:
        value=source['evaluation'][key]
        endpoints.append(dict(endpoint=label,unit=unit,previous_training_R3_MAE=before[key],fresh_R10_MAE=value,
            registered_bound=bound,within_bound=value<=bound,primary_acceptance_metric=label!='confidence'))
    with (DATA/'r10_4class/pooled/class_noise_comparison.csv').open(encoding='utf-8-sig',newline='') as f:
        cells=list(csv.DictReader(f))
    worst={}
    for endpoint,key in [('choice','choice_absolute_error_pp'),('DT','DT_absolute_error_ms'),('confidence','confidence_absolute_error_points')]:
        row=max(cells,key=lambda r:float(r[key]))
        worst[endpoint]=dict(class_name=row['class_name'],noise_percent=int(row['noise_percent']),absolute_error=float(row[key]))
    final=dict(schema='audited_prelocked_fourclass_R10_final_review_v1',status='complete_verified',
        reviewed_at_utc=datetime.now(timezone.utc).isoformat(),task='4class',
        **decision,
        claim_scope='Four-class task, same filtered human cohort and fixed720-image corpus.',
        overall_project_fit_accepted=False,overall_project_note='Joint acceptance is assessed separately.',
        active_policy_id=policy['policy_id'],active_policy=policy['policy_pin'],protocol_sha256=raw['protocol_sha256'],
        final_identity_sha256=identity,
        authentication_route='Fresh prelocked R10 capsule independently audited at raw counts, seeds, source/code/protocol hashes and all7200 fixed-decode paths; then unchanged active-policy pure assess_verified_task.',
        strict_legacy_bank_loader_used=False,legacy_prefix_fabricated=False,
        source_run=f"{download['ref']}/v{download['version']}",download=download,
        source_summary=pin(DATA/'summary.json'),endpoints=endpoints,
        native_neurons=4000,images=720,actual_repeats=10,actual_native_trials=7200,actual_native_batches=60,
        readout=source['readout'],native_parameters=source['native_parameters'],mu0=source['mu0'],
        fixed_confidence_mapping=source['confidence_mapping'],fixed_confidence_window_ms=50,fixed_DT_offset_s=source['fixed_DT_offset_s'],
        response_fraction=source['evaluation']['response_fraction'],confidence_C1_coverage=source['evaluation']['confidence_C1_coverage'],
        per_repeat_technical_guards_all_pass=True,
        background_control_decisions_total=sum(r['background_decisions'] for r in report['selected']['per_repeat_controls']),
        background_control_trials=200,
        preferred_control_accuracy_percent=sum(r['preferred_accuracy_percent'] for r in raw['controls']) / 10,
        uncertainty=dict(method=unc['method'],draws=unc['draws'],human_participants=20,actual_native_repeats=10,
            human_and_neural_separate=True,combined_primary=combined,
            report=pin(QA/'uncertainty_policy_review.json')),
        supplementary_t_tests=dict(family=unc['t_tests']['family'],p_value_is_acceptance_gate=False,
            raw_significant_cells=unc['t_tests']['cells_with_raw_p_below05'],Holm40_significant_cells=unc['t_tests']['cells_with_Holm_p_below05']),
        worst_cell_diagnostics=worst,all_cells_inside_human_uncertainty_required=False,
        figures=figures['files'],figure_size_mm=[173.8,160.],figure_QA=pin(QA/'figures/independent_figure_QA.json'),
        no_new_native_runs_during_review=True,no_parameter_refits=True,no_remote_changes=True)
    if (QA/'audit_failure.json').is_file():
        final['previous_failed_engineering_audit_attempt'] = dict(preserved=pin(QA/'audit_failure.json'))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify and report without registering any result')
    args = parser.parse_args()
    check_only = args.check_only or (OUT/'final_review.json').exists()
    final = prepare_review(assessment_only=check_only)
    accepted = final['descriptive_fourclass_final_fit_accepted']
    strong = final['optional_strong_statistical_support']
    if check_only or not accepted:
        print(json.dumps(dict(accepted=accepted, strong_support=strong, registered=False,
            reasons=final['policy_task_assessment']['reasons'],
            pending_guard_review=final['guard_review']['pending_review'])))
        return 0 if accepted else 1
    endpoints = final['endpoints']
    with (OUT/'endpoint_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(endpoints[0]));w.writeheader();w.writerows(endpoints)
    write(OUT/'final_review.json',final)
    text=persian_summary(final)
    (OUT/'FINAL_REVIEW_FA.txt').write_text(text,encoding='utf-8')
    reviewdir=OUT/'review';reviewdir.mkdir(exist_ok=True)
    for src in [QA/'independent_raw_and_endpoint_audit.json',QA/'full_fixed_R10_redecode_review.json',
                QA/'uncertainty_policy_review.json',QA/'timeout_guard_uncertainty_review.json',QA/'figures/independent_figure_QA.json']:
        shutil.copy2(src,reviewdir/src.name)
    if final['guard_review']['documented_review'] is not None:
        shutil.copy2(QA/'native_guard_review.json',reviewdir/'native_guard_review.json')
    compact=OUT/'R10_fourclass_review_and_figures.zip'
    files=[OUT/'final_review.json',OUT/'FINAL_REVIEW_FA.txt',OUT/'endpoint_summary.csv',
        *[p for p in (OUT/'figures').iterdir() if p.is_file()],*[p for p in reviewdir.iterdir() if p.is_file()],
        Path(final['figures']['PDF']['path']),HERE/'plot_fourclass_R10.py',QA/'review_uncertainty_policy.py',HERE/'seal_final_review.py']
    with zipfile.ZipFile(compact,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.is_relative_to(OUT):name=p.relative_to(OUT).as_posix()
            elif p.suffix=='.pdf':name='figures/'+p.name
            else:name='code/'+p.name
            z.write(p,name)
    pointer=dict(status='accepted_fourclass_descriptive_R10',task='4class',
        fourclass_final_fit_accepted=accepted,optional_strong_support=strong,overall_project_fit_accepted=False,
        final_review=pin(OUT/'final_review.json'),review_and_figures_archive=pin(compact),
        raw_outputs_archive=pin(OUT/'yasharrs_v1/complete_results.zip'),PDF=final['figures']['PDF'],
        protocol_sha256=final['protocol_sha256'],source_run=final['source_run'])
    write(ROOT/'WANG_FOURCLASS_FINAL_FIT_CURRENT.json',pointer)
    eventid='accepted_descriptive_fourclass_fresh_R10_'+final['final_identity_sha256']
    decisions=ROOT/'PROJECT_DECISIONS.jsonl'
    if eventid not in decisions.read_text(encoding='utf-8-sig'):
        with decisions.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(event_id=eventid,**pointer),ensure_ascii=False)+'\n')
    notes=ROOT/'PROJECT_NOTES_FA.txt'
    if eventid not in notes.read_text(encoding='utf-8-sig'):
        with notes.open('a',encoding='utf-8') as f:f.write('\n['+eventid+']\n'+text+'گزارش: '+str(OUT/'final_review.json')+'\n')
    print(json.dumps(dict(status=pointer['status'],fourclass_final_fit_accepted=accepted,strong_support=strong,
        overall_project_fit_accepted=False,endpoints=endpoints,review=pin(OUT/'final_review.json'),compact_archive=pin(compact)),ensure_ascii=False))


if __name__=='__main__':sys.exit(main())
