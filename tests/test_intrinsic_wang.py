"""Intrinsic circuit parameters, physical units and real image/native-slot plans."""
import numpy as np
import pytest
from decision.config import WangConfig
from decision.tunable import CircuitParameters,parameter_vectors,build_tunable_network
from behavioral.research.intrinsic_plan import make_search_plan,control_evidence


def data(k):
    return dict(classes=list(range(k)),samples={'test_noisy':[dict(source_id=f'{c}-{i}',label=c,noise_level=n)
        for c in range(k) for i in range(36) for n in (.68,.74,.8,.86,.92)]})


def test_parameters_change_recurrence_and_keep_exact_full_circuit_sizes():
    cfg=WangConfig(3,batch_size=2);a=CircuitParameters(1.4,.75,75,.85);b=CircuitParameters(1.9,1.25,150,1.15)
    v=parameter_vectors(cfg,[a,b])
    assert (cfg.n_e,cfg.n_i,cfg.pool_size)==(1600,400,240)
    assert len(v['wp'])==3200 and len(v['inhibition_i'])==800
    np.testing.assert_array_equal(v['wp'][:1600],a.w_plus)
    np.testing.assert_array_equal(v['wp'][1600:],b.w_plus)
    assert v['background_e_hz'][0]==2392*.85 and v['background_e_hz'][1000]==2400*.85
    assert v['background_i_hz'][400]==2400*1.15
    assert a.w_minus>b.w_minus
    with pytest.raises(ValueError):CircuitParameters(tau_nmda_ms=-1)
    with pytest.raises(ValueError):parameter_vectors(cfg,[a])


def test_compiled_intrinsic_run_arguments_carry_real_values_and_units():
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    cfg=WangConfig(3,batch_size=2,duration_ms=.1)
    model=build_tunable_network(cfg)
    a,b=CircuitParameters(),CircuitParameters(1.8,.8,140,1.1)
    arguments=model.circuit_run_args([a,b]);device=CPPStandaloneDevice();values={};tau_dimension=None
    for key,value in arguments.items():
        name,_,_,array=device._prepare_variableview_run_arg(key,value);values[key.name if key.name!='rates' else key.group_name]=array
        if key.name=='fit_tau_nmda':tau_dimension=value.dim
    assert len(arguments)==7
    assert values['fit_wp'][1600]==1.8 and values['fit_wm'][1600]==b.w_minus
    assert values['fit_tau_nmda'][1600]==pytest.approx(.14)
    assert tau_dimension==br.second.dim


@pytest.mark.parametrize('k',[3,4])
def test_search_has_ten_sources_per_class_all_noises_and_paired_slots(k):
    candidates=[dict(id='reference',circuit=CircuitParameters().to_dict()),dict(id='modified',circuit=CircuitParameters(1.8,.9,120,1.1).to_dict())]
    setting=dict(id='input',gain=32.,contrast=1.,window_ms=500.)
    plan=make_search_plan(data(k),f'{k}class',candidates,setting)
    assert len(plan['sources'])==10*k and len(plan['batches'])==24
    halves=[plan['batches'][:12],plan['batches'][12:]]
    for part in halves:
        assert part[0]['phase']=='background_control' and len(part[0]['items'])==20
        items=[i for b in part if b['phase']=='intrinsic_search' for i in b['items'] if i]
        assert len(items)==50*k and len({(i['source_id'],i['noise_level']) for i in items})==50*k
    assert [b['items'] for b in halves[0]]==[b['items'] for b in halves[1]]
    assert not plan['human_outcomes_included']


def test_physical_controls_remain_zero_or_have_known_label_free_hz():
    assert not control_evidence(dict(control='background'),3,100).any()
    np.testing.assert_array_equal(control_evidence(dict(control='equal'),4,200)*200,np.full((30,4),40.))
    v=control_evidence(dict(control='preferred',preferred=2),4,100)*100
    assert v[0,2]==pytest.approx(40*1.256) and v[0].mean()==pytest.approx(40)
    assert np.all(v==v[0])


def test_round_costs_include_failed_jobs_and_block_while_a_previous_job_is_running(tmp_path,monkeypatch):
    import json,hashlib
    from tools import build_wang_intrinsic_jobs as builder
    root=tmp_path/'repo';monkeypatch.setattr(builder,'ROOT',root)
    jobs=root/'dist/kaggle_parallel_vision/round-s1/jobs_manifest.json';jobs.parent.mkdir(parents=True)
    job=dict(job='circuit',account='yasharrs',kernel_slug='yasharrs/circuit',wall_seconds=3600)
    jobs.write_text(json.dumps(dict(run_id='round-s1',jobs=[job])))
    state=tmp_path/'work/kaggle_parallel_vision/round-s1/deployment.json';state.parent.mkdir(parents=True)
    saved=dict(ref=job['kernel_slug'],version_number=1,status='RUNNING')
    state.write_text(json.dumps(dict(jobs={'circuit':saved})))
    with pytest.raises(ValueError,match='still active'):builder.previous_costs('round','yasharrs')
    saved['status']='ERROR';state.write_text(json.dumps(dict(jobs={'circuit':saved})))
    remote=state.parent/'remote.json';remote.write_text('{}')
    inventory=state.parent/'artifact_inventory/circuit.json';inventory.parent.mkdir()
    inventory.write_text(json.dumps(dict(backup_complete=True,ref=job['kernel_slug'],version_number=1,
        files=[dict(name='remote_job_manifest.json',local_path=str(remote),sha256=hashlib.sha256(remote.read_bytes()).hexdigest())])))
    used,attempts=builder.previous_costs('round','yasharrs')
    assert used==3600 and attempts[0]['conservative_full_budget']
