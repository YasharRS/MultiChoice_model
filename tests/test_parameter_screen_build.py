import pytest
from tools import build_wang_parameter_screen as builder
from behavioral.pilot.common import write,sha
from decision.extended import ExtendedCircuit


def test_native_screen_reserves_setup_and_final_save_without_renewing_account_cap():
    assert builder.screen_budget(0.,64)==(3600,2798.)
    assert builder.screen_budget(11602.,64)==(2798,2798.)
    for used in (11602.1,14400.,float('nan'),-1.):
        with pytest.raises(ValueError):builder.screen_budget(used,64)


def test_failed_attempts_and_related_phases_are_retained_once(monkeypatch):
    def previous(round_id,account):
        assert account=='yshahir'
        return 100.,[dict(ref=round_id+'/failed',version=1,status='ERROR',wall_seconds=100.)]
    monkeypatch.setattr(builder,'previous_costs',previous)
    base=dict(round_id='older',source_round_id='oldest',additional_previous_scientific_rounds={'oldest':{},'older':{}})
    used,attempts,history=builder.costs('current','yshahir',base)
    assert used==100 and len(attempts)==1 and set(history)=={'older','oldest'}
    assert sum(h['gpu_wall_seconds'] for h in history.values())==200.
    monkeypatch.setattr(builder,'previous_costs',lambda *args:(100.,[dict(ref='duplicate',version=1)]))
    with pytest.raises(ValueError,match='two budget phases'):builder.costs('current','yshahir',base)


def qualified_fixture(tmp_path):
    setting=dict(id='balance-05',circuit=ExtendedCircuit(tau_nmda_ms=150.,background_scale=.95).to_dict(),
                 evidence_case='locked',mapping_sha256='frozen',gain=8.,contrast=1.,window_ms=1000.)
    rows=tmp_path/'controls.jsonl'
    import json
    rows.write_text(''.join(json.dumps(dict(batch=i//20,slot=i%20,setting=dict(setting,physical_candidate_id='balance-05'))) + '\n' for i in range(40)))
    raw=tmp_path/'raw.json';write(raw,dict(schema='robust_wang_verified_bank_v1',status='verified',
                                        jobs=[dict(task='4class',status='verified',native_trials=480)]))
    bank=tmp_path/'bank.json'
    write(bank,dict(schema='verified_intrinsic_control_dominance_bank_v1',status='verified',human_fitting_allowed=False,
        native_source_proof=str(raw),native_source_proof_sha256=sha(raw),
        registered_views=[dict(id='g075',gate_fraction=.75)],
        jobs=[dict(task='4class',native_trials=480,endpoint_path=str(rows),endpoint_sha256=sha(rows),
                   background_crossings={'balance-05-g075':{'25.0':0}},
                   preferred_controls={'balance-05-g075':{'25.0':{'eligible':True}}})]))
    record=dict(id='balance-05',setting=setting,eligible_gates=[.75])
    review=tmp_path/'review.json'
    write(review,dict(schema='intrinsic_control_constraint_review_v1',task='4class',
                     status='qualified_points_require_human_stimulus_screen',human_fit_evaluated=False,
                     neural_image_trials=0,bank_sha256=sha(bank),nominees=[record],records=[record]))
    return review,bank,setting


def test_next_native_study_requires_actual_qualified_values_and_immutable_controls(tmp_path):
    review,bank,setting=qualified_fixture(tmp_path)
    chosen,binding=builder.qualified_nominee(review,bank,'4class','balance-05','locked','frozen')
    assert chosen==setting and binding['bank_sha256']==sha(bank)
    assert binding['eligible_gates']==[.75] and binding['human_fit_evaluated'] is False
    assert binding['no_automatic_submission']
    for task,name,case,mapping in [('3class','balance-05','locked','frozen'),('4class','not-nominated','locked','frozen'),
                                   ('4class','balance-05','other','frozen'),('4class','balance-05','locked','changed')]:
        with pytest.raises(ValueError):builder.qualified_nominee(review,bank,task,name,case,mapping)
    # A file change after qualification cannot silently become a new candidate.
    bank.write_text(bank.read_text()+' ')
    with pytest.raises(ValueError,match='qualification review'):builder.qualified_nominee(review,bank,'4class','balance-05','locked','frozen')


def test_control_nominee_cannot_swap_in_untested_intrinsic_values(tmp_path):
    review,bank,_=qualified_fixture(tmp_path)
    from behavioral.pilot.common import read
    document=read(review)
    document['nominees'][0]['setting']['circuit']['w_plus']=1.7
    document['records'][0]=document['nominees'][0]
    write(review,document)
    with pytest.raises(ValueError,match='actual simulated controls'):
        builder.qualified_nominee(review,bank,'4class','balance-05','locked','frozen')


def test_registered_threshold_sensitivity_keeps_primary25hz_results_reproducible():
    from tools.build_parameter_dominance_bank import registered_views
    old=registered_views();family=registered_views((10.,15.,20.,25.,30.,35.,40.))
    assert len(old)==3 and all(v['threshold_hz']==25. for v in old)
    assert [v['id'] for v in old]==['dominance-g000','dominance-g050','dominance-g075']
    assert len(family)==21 and len({v['id'] for v in family})==21
    assert {v['margin_hz'] for v in family}=={5.}
    with pytest.raises(ValueError):registered_views((1.,100.))
