import numpy as np
import pytest
from decision.config import WangConfig
from decision.recurrence_ablation import RecurrenceCircuit,switches
from behavioral.research.recurrence_nominal import nominal_programs


def test_switches_are_true_binary_removals_and_canonical():
    with pytest.raises(ValueError):RecurrenceCircuit(recurrent_E_switch=.5)
    value=RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.).to_dict()
    assert RecurrenceCircuit.from_dict(value).to_dict()==value
    with pytest.raises(ValueError):RecurrenceCircuit.from_dict(dict(value,recurrence_disabled=False))


def test_independent_replica_switches_and_external_identity():
    cfg=WangConfig(3,batch_size=2)
    rows=[RecurrenceCircuit(),RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.)]
    vectors=switches(cfg,rows)
    for name,count in (('Ee',1600),('Ei',400),('Ie',1600),('Ii',400)):
        assert np.array_equal(vectors[name],np.r_[np.ones(count),np.zeros(count)])
    assert rows[0].background_scale==rows[1].background_scale==1.


@pytest.mark.parametrize('k',[3,4])
def test_paired_label_free_drive_conserves_total_and_stays_in_Hz_domain(k):
    programs=list(nominal_programs(k,[1.,4.,16.,64.]))
    assert len(programs)==5
    assert np.array_equal(programs[0][2],np.zeros((20,k)))
    for phase,gain,rates,items in programs[1:]:
        np.testing.assert_allclose(rates.sum(1),40*k*gain,rtol=0,atol=1e-9)
        assert rates.max()*.1/1000<1
        for slot,item in enumerate(items):
            if item['preferred']>=0:assert np.argmax(rates[slot])==item['preferred']


def test_dashboard_does_not_turn_the_canary_into_human_fitting(tmp_path,monkeypatch):
    from datetime import datetime,timezone
    from tools.watch_research import enrich,current_wang_bo
    from tools.wang_bo_dashboard import attach
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry:[])
    monkeypatch.setattr('tools.wang_bo_dashboard.current',lambda root:dict(run_id='canary'))
    job=dict(job='canary',account='yasharrs',n_choices=3,tasks=['3class'],
        run_id='canary',kernel_slug='yasharrs/canary',current_recurrence_ablation_v29=True)
    saved=dict(version_number=1,ref=job['kernel_slug'],status='RUNNING')
    entry=dict(job=job,saved=saved,state_path=tmp_path/'deployment.json')
    row=enrich(dict(job='canary',account='yasharrs',version=1,status='RUNNING',lines=[]),
        entry,datetime.now(timezone.utc))
    assert current_wang_bo(job) and not row['gpu_fresh']
    assert 'no image or human fitting' in row['role']
    context=attach(dict(rows=[row],controller=None),tmp_path,lambda files:{})['context']
    assert 'recurrence ON/OFF' in context['research_stage']['name']
    assert context['research_stage']['human_goal_complete'] is False
