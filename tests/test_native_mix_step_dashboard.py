from tools.watch_research import current_wang_bo,research_round_id
from tools.class_mix_step_dashboard_status import role,stage,verified_choices


def test_only_explicit_native_flags_enter_current_optimizer_view():
    assert not current_wang_bo({})
    assert not current_wang_bo({'current_class_mix_step_v29':False})
    assert current_wang_bo({'current_class_mix_step_v29':True})
    assert research_round_id({'run_id':'20261031t201300z-mix-native-search-stamp','jobs':[{'current_class_mix_step_v29':True}]})=='20261031t201300z'


def test_completion_never_implies_review_or_human_fit(tmp_path):
    job=dict(run_id='exact-run',native_plan={'candidates':[dict(class_mix_strength=2.,contrast=.25)]},class_mix_step_design={'point_index':0})
    assert verified_choices(tmp_path,job['run_id']) is None
    assert 'actual native optimization' in role(job)
    assert 'still require independent review' in stage(tmp_path,job,'COMPLETE')
    assert 'behavioral fit pending' in stage(tmp_path,job,'RUNNING')
