from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
import pytest
from tools import score_incumbent_precision as scorer


def test_original_J_and_five_guards_cannot_rescue_a_choice_failure():
    raw=dict(choice_jsd=1.,accuracy_mae=2.,DT_mean_mae_s=3.,RT_mean_mae_s=4.,C_mean_mae=5.)
    margins=dict(choice_jsd=1.,accuracy=1.,DT=1.,RT=1.,C=1.)
    assert scorer.joint_from_raw(raw,margins)['total']==pytest.approx(10/3)
    ref=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.1,tie_fraction=0.,timeout_fraction=0.)
    for field in ref:
        candidate=dict(ref);candidate[field]+=1e-5
        gate=scorer.choice_gate(candidate,ref,True)
        assert not gate['eligible'] and not gate['guards'][field]
        assert scorer.constraint_deltas(candidate,ref)[field]>0
    with pytest.raises(ValueError):scorer.constraint_deltas(dict(ref,choice_jsd=math.nan),ref)


def test_legacy_bank_cannot_masquerade_as_new_mean_matched_paths(monkeypatch):
    monkeypatch.setattr(scorer,'registration_inputs',lambda *a: ({},{},{}))
    monkeypatch.setattr(scorer,'read',lambda p:dict(schema='verified_class_shared_coupling_full_noisy_R1_v33',status='verified'))
    with pytest.raises(ValueError,match='NEW event-variance bank'):
        scorer.load_native_entry('bank','registration','3class','point',[],{})


def test_current_anchor_requires_actual_raw_replay_and_exact_physical_owner():
    anchor=dict(sha256='f'*64,ref='owner/notebook',version=1,batch=6)
    proof=dict(status='verified',anchor_sha256=anchor['sha256'],checks=dict(passed=True,checks=dict(counts=True,rasters=True)),
        source_ref=anchor['ref'],source_version=1,source_batch=6,technical_anchor_not_a_scored_new_trial=True)
    scorer.replay_anchor(proof,anchor,'current')
    for edit in (
        lambda p:p['checks']['checks'].update(rasters=False),
        lambda p:p.update(source_version=2),
        lambda p:p.update(source_batch=5),
        lambda p:p.update(technical_anchor_not_a_scored_new_trial=False),
        lambda p:p.update(anchor_sha256='0'*64),
    ):
        bad=deepcopy(proof);edit(bad)
        with pytest.raises(ValueError,match='replay required'):scorer.replay_anchor(bad,anchor,'current')


def test_all_current_input_properties_frozen_not_only_class_weights(monkeypatch):
    template=dict(parameters=dict(mix=0.,gain=1.,temporal_tilt=0.),mapping_sha256='old',
        parent=dict(circuit=dict(tau_nmda_ms=100.),positive_scale95=1.1),TRAIN_signature='train',window_ms=1000)
    spec=dict(template_manifest='template',frozen_input_parameters=dict(mix=.4,gain=1.08,temporal_tilt=-.1),
        circuit=dict(tau_nmda_ms=100.))
    monkeypatch.setattr(scorer,'bound',lambda p:deepcopy(template))
    monkeypatch.setattr(scorer,'mapping_identity',lambda m:'new')
    actual=deepcopy(template);actual.update(parameters=spec['frozen_input_parameters'],mapping_sha256='new')
    scorer.frozen_input_family(SimpleNamespace(manifest=actual),dict(tasks={'4class':spec}),'4class')
    for edit in (
        lambda m:m['parameters'].update(gain=1.),
        lambda m:m['parent'].update(positive_scale95=2.),
        lambda m:m['parent']['circuit'].update(tau_nmda_ms=120.),
        lambda m:m.update(TRAIN_signature='foreign'),
        lambda m:m.update(window_ms=500),
    ):
        bad=deepcopy(actual);edit(bad)
        with pytest.raises(ValueError):scorer.frozen_input_family(SimpleNamespace(manifest=bad),dict(tasks={'4class':spec}),'4class')


def test_registration_cannot_change_objective_or_promote_M2(monkeypatch):
    common=dict(protocol='protocol',stimulus_preparation='stimuli',confidence_families={'3class':'M1','4class':'parametric'},
        objective_formula='fixed_J',choice_guards=list(scorer.GUARDS),nonworse_tolerance=1e-12,
        attempt_watchdogs_seconds=dict(histogram=10.,confidence=120.,parametric=120.),max_nfev=2000)
    reg=dict(common,schema=scorer.SCHEMA,context='source_0',held_outcomes_used=False,max_fit_processes=2,
        threads_per_process=1,worker_watchdog_seconds=1200.,feasibility_reference='original_cached_reference',
        parent_comparison='separate_diagnostic_not_new_feasibility',prior_objective='prior',precision_registration='physical',
        native_design='design',source_sha256={})
    physical=dict(schema='goal34_registered_fixed_incumbent_precision_interaction',shared_objective='prior',
        original_J_and_five_choice_guards_unchanged=True,tasks={'3class':dict(parent_measurement='parent')})
    values=dict(prior=common,physical=physical,design=dict(registration='physical'),parent={})
    monkeypatch.setattr(scorer,'bound',lambda p:deepcopy(values[p]));monkeypatch.setattr(scorer,'REQUIRED_SOURCES',())
    monkeypatch.setattr(scorer,'read',lambda p:reg)
    scorer.registration_inputs('registration','3class')
    for field,value in [('objective_formula','different'),('confidence_families',{'3class':'M2','4class':'parametric'}),
            ('max_fit_processes',3),('held_outcomes_used',True),('parent_comparison','replace_original_guards')]:
        original=reg[field];reg[field]=value
        with pytest.raises(ValueError):scorer.registration_inputs('registration','3class')
        reg[field]=original


def test_failed_native_controls_preserved_without_any_observer_fit(tmp_path,monkeypatch):
    import tools.summarize_pooled_human_fit as summary
    parent=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.1,tie_fraction=0.,timeout_fraction=0.)
    reg=dict(native_costs_to_bind_at_fit='costs',source_sha256={'source':'digest'})
    bank_binding=dict(path='bank',sha256='bankhash'); jobs=dict(path='jobs',sha256='jobhash');terminal=dict(path='terminal',sha256='terminalhash')
    data=dict(reg=reg,fold=dict(train_signature='train',human_human_margins=dict(choice_jsd=1.,accuracy=1.,DT=1.,RT=1.,C=1.)),
        train=[{}],entry=dict(parameters={'sensory_event_scale':1.5},candidate=dict(mapping_sha256='mapping'),human_supervised_connector=True),
        rows=[{}],reference_endpoint='reference',endpoint='endpoint',models=dict(candidate=parent,reference=parent),
        gate=dict(eligible=False,controls_eligible=False,guards={n:True for n in parent}),target=SimpleNamespace(groups=[(.68,0)],matrix=np.zeros((1,5))),
        parent_measurement='parent_result',parent_choice_metrics=parent,bank=dict(jobs_manifest=jobs,terminal_state=terminal))
    costs=dict(schema='goal34_native_precision_append_only_costs_v1',status='native_bank_verified',verified_bank=bank_binding,
        jobs_manifest=jobs,terminal_state=terminal,all_prior_charges_retained=True,new_charge_is_this_block_only=True,prior_costs=['old'])
    monkeypatch.setattr(scorer,'prepare',lambda *a:data);monkeypatch.setattr(scorer,'read',lambda p:costs)
    monkeypatch.setattr(scorer,'bind',lambda p:bank_binding if str(p)=='bank' else dict(path=str(p),sha256='digest'))
    monkeypatch.setattr(scorer,'calibrate_and_verify',lambda *a:pytest.fail('Native-control failure must not launch an observer'))
    monkeypatch.setattr(summary,'learn_noimage',lambda *a:{})
    monkeypatch.setattr(summary,'predict_noimage',lambda *a:None)
    monkeypatch.setattr(summary,'metrics_for_prediction',lambda *a:dict(choice_jsd=.1,accuracy_mae=.1,DT_mean_mae_s=.1,RT_mean_mae_s=.1,C_mean_mae=.1))
    result=scorer.score('registration','bank','reference','3class','point',tmp_path/'score','cache')
    assert result['status']=='native_control_infeasible' and result['objective'] is None
    assert not result['observer_fits_started']
    assert (tmp_path/'score/result.json').exists() and (tmp_path/'score/ownTRAIN_choices.json').exists()
    with pytest.raises(FileExistsError):scorer.score('registration','bank','reference','3class','point',tmp_path/'score','cache')
