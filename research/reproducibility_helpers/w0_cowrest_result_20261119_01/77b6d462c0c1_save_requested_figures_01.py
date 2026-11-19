"""Preserve only the requested reviewed result/figures; optimization remains paused."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(p):return json.loads(Path(p).read_bytes())


def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)


def main():
    scope='w0_cowrest_result_20261119_01';dest=R/'research/reviews'/scope;helper=R/'research/reproducibility_helpers'/scope
    dest.mkdir();helper.mkdir()
    reviewpath=O/'W0_CowRest_native_independent_review_01/report.json';review=read(reviewpath)
    assert pin(reviewpath)['sha256']=='2ec6da9df063fb7a8e4be91df081a4bf05d12a368ad2fd9988a1f1a3efbf1bce'
    plot=O/'W0_CowRest_figures_01';figures=read(plot/'report.json');bank=read(review['verified_bank']['path'])
    assert figures['all20_cell_accuracy_and_DT_errors_reproduce_independent_review'] and figures['goal_remains_paused']
    proof_files=[reviewpath,Path(review['completion_record']['path']),Path(review['verified_bank']['path']),Path(review['cost_ledger']['path']),
        plot/'report.json',plot/'plot_values.json',*[Path(x['path']) for x in figures['plots']],
        O/'W0_CowRest_figures_01_operational_01/runtime.json']
    source_files=[I/'plot_reviewed_W0_CowRest_result_01.py',P/'requested_accuracy_DT_figures_registration_01.json',Path(__file__)]
    copied=[]
    for files,folder in [(proof_files,dest),(source_files,helper)]:
        for source in files:
            raw=source.read_bytes();value=pin(source);target=folder/(value['sha256'][:12]+'_'+source.stem[:48]+source.suffix)
            assert len(str(target))<245
            with target.open('xb') as f:f.write(raw)
            assert target.read_bytes()==source.read_bytes()
            copied.append(dict(original=value,repository_copy=pin(target),byte_exact=True))
    archive=put(dest/'byte_exact_manifest.json',dict(schema='requested_W0_result_figures_byte_exact_archive_v1',
        files=copied,all_copies_byte_verified=True,no_raw_human_rows_or_individual_arrays_copied=True,goal_remains_paused=True))
    costs=put(dest/'measured_costs.json',dict(schema='W0_CowRest_terminal_result_and_requested_figures_actual_costs_v1',
        previous=pin(R/'research/reviews/cowrest_20261119_01/measured_costs.json'),
        native_ledger=review['cost_ledger'],native_device_seconds=review['native_device_seconds'],
        independent_review_CPU_seconds=review['CPU_process_seconds'],collector_CPU_seconds=bank['collector_CPU_seconds'],
        figures_CPU_seconds=figures['process_CPU_seconds'],figures_wall_seconds=figures['wall_seconds'],
        old_pending_GPU_charge_now_measured_not_an_additional_repeated_run=True,
        prior_fit_and_failed_attempt_costs_preserved=True,overlapping_cost_ancestry_not_double_summed=True,
        authoritative_billed_wall_seconds=None,new_GPU_runs_for_plot_request=0,new_fits=0,accepted=False))
    result=put(R/'research/W0_COW_REST_NATIVE_RESULT_20261119.json',dict(
        schema='W0_CowRest_independently_reviewed_native_R1_result_and_requested_figures_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        exact_ref=review['exact_ref'],version=1,independent_native_review=pin(reviewpath),files_rehashed=442,
        DATA_paths=1440,images_per_role=720,human_rows=14324,people=20,repeats=[0],reference_array_comparisons=468,
        scores=review['independent_stdlib_scores'],J_reduction_percent=review['J_reduction_percent'],
        guard_deltas=review['five_guard_deltas'],all_five_R1_point_guards_nonworse=False,
        interpretation='The new shared head reduces choiceJSD and marginal response bias, but accuracyMAE and max-cost are worse. DT error is almost unchanged. R1 does not establish a new accepted model or neural SEM.',
        unchanged_reference_remains_available=True,final_model_not_selected=True,
        requested_figures=pin(plot/'report.json'),visual_QA='All three PNGs inspected: readable legends, complete panels, correct fixed axes and units; green/positive error reduction means closer to the human mean.',
        plots_use_raw_native_choices_and_fixed_additive_DT_clock=True,
        human_SEM_across20_people=True,model_SEM_unavailable_from_one_actual_repeat=True,
        archive=archive,costs=costs,goal_remains_paused=True,new_submissions_for_this_request=0,new_fits=0,accepted=False))
    attrs=R/'.gitattributes';content=attrs.read_bytes()
    with attrs.open('ab') as f:
        for line in [f'research/reviews/{scope}/** -text -whitespace',f'research/reproducibility_helpers/{scope}/** -text -whitespace','research/W0_COW_REST_NATIVE_RESULT_20261119.json -text']:
            if line.encode() not in content:f.write(('\n'+line+'\n').encode())
    with (R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('ab') as f:
        f.write(('\n'+datetime.now(timezone.utc).isoformat()+' | Requested W0 pooled/perclass raw accuracy and fixed-offsetDT figures from the complete independent442-file/1440path review; all20class-noise errors replay exactly. Added signed absolute-error reduction map, human20-personSEM, no inventedR1neuralSEM. PrimaryaccuracyMAE9.21618->9.35507pp; DTMAE43.90485->43.81847ms; J+1.50701%. Cow74-92 andCar86 closer; Cup92/Pear74/Pear92 further. All figures/source/numeric values/review/costs byte-preserved. Goal remains PAUSED; no new fitting or Kaggle submission.\n').encode('utf8'))
    print(json.dumps(dict(result=result,archive=archive,costs=costs,copies=len(copied),goal_remains_paused=True)))


if __name__=='__main__':main()
