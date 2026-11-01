import hashlib
import io
import json
from pathlib import Path
from rich.console import Console
from tools.watch_research import linked_readout_progress,local_label


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def setup(tmp_path,*,with_four=False):
    repo=tmp_path/'repo';repo.mkdir()
    base=tmp_path/'work/iterative_human_fit/round'
    fit=base/'matched_case_human/fit_3class'
    section={'fits':{'3class':str(fit)},'reviews':{}}
    if with_four:section['fits']['4class']=str(base/'matched_case_human/fit_4class')
    save(base/'continuation.json',{'matched_case_human_comparison':section})
    return repo,base,fit,section


def complete_result(task='3class'):
    return dict(schema='nested_matched_frozen_SNN_Wang_human_fit_v1',task=task,status='complete',
        native_repeats_per_image=1,full_human_fit_acceptance_met=False,
        folds=[dict(grouping=g,fold=f,status='converged',models={n:{'status':'converged'} for n in ('reference','selected')})
               for g in ('source','subject') for f in range(5)])


def test_paired_learning_fit_has_its_own_scope_and_requires_independent_review(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    save(base/'continuation.json',{'paired_learning_human_comparison':section})
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='not_started' and row['comparison_family']=='paired_learning'
    result=complete_result();result['schema']='nested_paired_learning_human_fit_v1'
    save(fit/'result.json',result)
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='review_pending' and row['fit_complete']
    assert 'SG' in row['stage'] and 'class-modulated STDP' in row['stage']
    assert not row['human_fit_accepted'] and not row['independent_review_verified']


def test_actual_running_progress_and_not_started_four_class_do_not_claim_liveness(tmp_path):
    repo,base,fit,section=setup(tmp_path,with_four=True)
    save(fit/'progress.json',dict(task='3class',status='running',phase='inner_refined_confirmation',
        grouping='source',fold=2,candidate='trained__case-inhibition__g0-h20-d50',
        view=43,readout_id='g0-h20-d50',inner_fold=1,inner_candidates_done=250,remaining_seconds=120.))
    rows=linked_readout_progress('round',repo);by_task={r['task']:r for r in rows}
    three=by_task['3class'];four=by_task['4class']
    assert three['status']=='progress_recorded' and three['view']==43
    assert not three['process_liveness_verified'] and not three['fit_complete']
    assert not three['independent_review_verified'] and not three['full_human_fit_acceptance_met']
    label=local_label(three)
    for part in ('groups source','fold 3/5','inner fold 2/3','view 43','readout g0-h20-d50','screened 250','120s left'):
        assert part in label
    assert four['status']=='not_started' and 'progress_age_seconds' not in four
    # Missing timestamps must not break sorting/formatting in the rich CPU panel.
    from tools.research_dashboard import cpu_panel
    out=io.StringIO();Console(file=out,width=180).print(cpu_panel({'local':rows},height=30))
    assert 'not_started' in out.getvalue()


def test_terminal_complete_result_overrides_stale_running_progress_and_requires_review(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    save(fit/'progress.json',dict(task='3class',status='running',phase='inner_moment_screen',remaining_seconds=777.,
        grouping='source',fold=2,candidate='stale-candidate',view=43,inner_fold=1))
    save(fit/'result.json',complete_result())
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='review_pending' and row['fit_complete']
    assert row['phase']=='fit_complete_review_pending' and 'remaining_seconds' not in row
    assert row['outer_folds_complete']==10 and row['outer_folds_total']==10
    assert not row['independent_review_verified'] and not row['human_fit_accepted']
    assert 'candidate' not in row and 'view' not in row and 'fold' not in row
    assert 'independent review pending' in local_label(row)
    assert 'outer folds 10/10' in local_label(row)


def test_bound_independent_review_is_separate_from_full_human_acceptance(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    result=fit/'result.json';save(result,complete_result())
    review=base/'matched_case_human/review_3class'
    section['reviews']['3class']=str(review)
    save(base/'continuation.json',{'matched_case_human_comparison':section})
    proof=dict(schema='verified_nested_matched_frozen_SNN_Wang_human_review_v1',status='verified',task='3class',
        native_repeats_per_image=1,full_human_fit_acceptance_met=False,
        within_human_bounds={'choice_jsd':True,'time_quantile':True,'confidence_quantile':True},
        proof=dict(fit_result_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
                   outer_selections_checked=10,outer_scores_reconstructed=20))
    save(review/'comparison.json',proof)
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='complete' and row['independent_review_verified']
    assert row['phase']=='independent_review_complete' and not row['full_human_fit_acceptance_met']
    assert 'human fit not accepted' in local_label(row)
    # Explicit JSON paths work too; a proof for another result cannot verify this fit.
    section['reviews']['3class']=str(review/'comparison.json')
    save(base/'continuation.json',{'matched_case_human_comparison':section})
    proof['proof']['fit_result_sha256']='0'*64;save(review/'comparison.json',proof)
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='review_pending' and not row['independent_review_verified']


def test_incomplete_or_invalid_terminal_result_beats_stale_complete_progress(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    save(fit/'progress.json',dict(task='3class',status='complete',phase='complete',remaining_seconds=10))
    result=complete_result();result['status']='incomplete_or_nonconverged';result['folds']=result['folds'][:4]
    save(fit/'result.json',result)
    row=linked_readout_progress('round',repo)[0]
    assert row['status']=='incomplete_or_nonconverged' and not row['fit_complete']
    assert row['phase']=='terminal_fit_requires_review' and row['outer_folds_complete']==4
    result=complete_result();result['folds'][0]['models']['selected']['status']='no_converged_fit'
    save(fit/'result.json',result)
    assert linked_readout_progress('round',repo)[0]['status']=='needs_review'


def test_links_cannot_read_fits_or_reviews_outside_the_research_archive(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    save(fit/'result.json',complete_result())
    outside=tmp_path/'outside'
    save(outside/'result.json',complete_result('4class'))
    section['fits']['4class']=str(outside);section['reviews']['3class']=str(outside/'comparison.json')
    save(base/'continuation.json',{'matched_case_human_comparison':section})
    rows=linked_readout_progress('round',repo)
    assert len(rows)==1 and rows[0]['task']=='3class'
    assert rows[0]['status']=='review_pending' and 'independent_review_path' not in rows[0]


def test_gap_integral_progress_is_separate_and_cannot_use_original_family_review(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    gap=base/'gap_integral_readout/fit_3class';review=base/'gap_integral_readout/review_3class'
    result=complete_result();result['schema']='nested_gap_integral_matched_human_fit_v1'
    save(gap/'result.json',result)
    proof=dict(schema='verified_nested_matched_frozen_SNN_Wang_human_review_v1',status='verified',task='3class',
        native_repeats_per_image=1,full_human_fit_acceptance_met=False,
        proof=dict(fit_result_sha256=hashlib.sha256((gap/'result.json').read_bytes()).hexdigest(),
                   outer_selections_checked=10,outer_scores_reconstructed=20))
    save(review/'comparison.json',proof)
    save(base/'continuation.json',dict(matched_case_human_comparison=section,
        gap_integral_human_comparison=dict(fits={'3class':str(gap)},reviews={'3class':str(review)})))
    rows=linked_readout_progress('round',repo)
    assert len(rows)==2
    original,integral=rows
    assert original['comparison_family']=='matched' and original['status']=='not_started'
    assert integral['comparison_family']=='gap_integral' and integral['status']=='review_pending'
    assert integral['fit_complete'] and not integral['independent_review_verified']
    assert 'gap-integral' in integral['stage'] and not integral['human_fit_accepted']
    proof['schema']='verified_nested_gap_integral_matched_human_review_v1';save(review/'comparison.json',proof)
    integral=linked_readout_progress('round',repo)[1]
    assert integral['status']=='complete' and integral['independent_review_verified']
    assert not integral['full_human_fit_acceptance_met']


def test_intrinsic_image_fit_cannot_borrow_a_gap_family_review(tmp_path):
    repo,base,fit,section=setup(tmp_path)
    folder=base/'control_image_human_comparison/fit_3class';review=base/'control_image_human_comparison/review_3class_01'
    result=complete_result();result['schema']='nested_control_qualified_intrinsic_human_fit_v1'
    save(folder/'result.json',result)
    proof=dict(schema='verified_nested_gap_integral_matched_human_review_v1',status='verified',task='3class',
        native_repeats_per_image=1,full_human_fit_acceptance_met=False,
        proof=dict(fit_result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),
                   outer_selections_checked=10,outer_scores_reconstructed=20))
    save(review/'comparison.json',proof)
    save(base/'continuation.json',dict(control_image_human_comparison=dict(fits={'3class':str(folder)},reviews={'3class':str(review)})))
    row=linked_readout_progress('round',repo)[0]
    assert row['comparison_family']=='control_images' and row['fit_complete'] and row['status']=='review_pending'
    assert 'excitation/inhibition' in row['stage'] and not row['human_fit_accepted']
    proof['schema']='verified_nested_control_qualified_intrinsic_human_review_v1';save(review/'comparison.json',proof)
    row=linked_readout_progress('round',repo)[0]
    assert row['independent_review_verified'] and not row['full_human_fit_acceptance_met']
