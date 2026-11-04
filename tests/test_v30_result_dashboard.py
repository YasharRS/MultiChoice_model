from tools.v30_native_result_dashboard import stage_label,job_line,local_rows,applies,reviewed


def test_partial_choice_gain_never_becomes_a_complete_human_fit(tmp_path):
    proof=dict(new_actual_image_paths=3150,published_files=4977,_refs={'account/current'},comparisons=[dict(
        candidate=dict(components={'total':1.11},raw={'C_mean_mae':7.04}),reference=dict(components={'total':1.15},raw={'C_mean_mae':6.12}))])
    assert reviewed(tmp_path) is None
    assert applies(proof,{'kernel_slug':'account/current'}) and not applies(proof,{'kernel_slug':'account/new'})
    assert 'confidence worse' in stage_label(proof) and 'not accepted' in stage_label(proof)
    assert 'control failed' in job_line(proof,{'current_recurrence_image_v30':True})
    assert all(r['full_human_fit_acceptance_met'] is False for r in local_rows(proof))
