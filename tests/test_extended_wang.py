"""Added intrinsic parameters must reach the executed neuron graph and plan."""
import numpy as np
import pytest
from decision.config import WangConfig
from decision.extended import ExtendedCircuit,build_extended_network,parameter_vectors_extended
from decision.inputs import RateSchedule
from behavioral.research.extended_plan import make_search_plan
from tests.test_intrinsic_wang import data


def test_extended_parameters_enter_physical_executable_arrays():
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    cfg=WangConfig(4,batch_size=2,duration_ms=.1)
    model=build_extended_network(cfg)
    a=ExtendedCircuit(selective_recurrence_scale=.5,excitatory_tau_ms=30.)
    b=ExtendedCircuit(selective_recurrence_scale=1.2,excitatory_tau_ms=12.)
    values=parameter_vectors_extended(cfg,[a,b])
    assert values['wp'][0]==.8 and values['wp'][1600]==pytest.approx(1.92)
    assert values['wm'][0]==pytest.approx(a.w_minus*.5)
    assert values['excitatory_tau_ms'][1600]==12.
    arguments=model.run_args(RateSchedule(np.zeros((1,2,4))),[a,b])
    device=CPPStandaloneDevice();prepared={}
    for key,value in arguments.items():
        if key is model.stimulus_rates:continue
        _,_,_,array=device._prepare_variableview_run_arg(key,value)
        prepared[key.name if key.name!='rates' else key.group_name]=array
        if key.name=='tau':assert value.dim==br.second.dim
    assert len(arguments)==9
    assert prepared['fit_wp'][1600]==pytest.approx(1.92)
    assert prepared['tau'][0]==pytest.approx(.03) and prepared['tau'][1600]==pytest.approx(.012)
    assert model.config.n_e==1600 and model.config.n_i==400


@pytest.mark.parametrize('k',[3,4])
def test_extra_dimensions_survive_complete_native_plan_and_crn_alignment(k):
    a=ExtendedCircuit();b=ExtendedCircuit(selective_recurrence_scale=.4,excitatory_tau_ms=35.)
    candidates=[dict(id='original',circuit=a.to_dict()),dict(id='new',circuit=b.to_dict())]
    plan=make_search_plan(data(k),f'{k}class',candidates,dict(gain=32.,contrast=1.,window_ms=500.))
    assert plan['circuit_variant']=='extended_runtime_v2'
    assert len(plan['batches'])==24
    for batch in plan['batches'][12:]:assert batch['setting']['circuit']==b.to_dict()
    assert [b['items'] for b in plan['batches'][:12]]==[b['items'] for b in plan['batches'][12:]]


def test_unsafe_extended_parameters_are_rejected():
    with pytest.raises(ValueError):ExtendedCircuit(excitatory_tau_ms=0)
    with pytest.raises(ValueError):ExtendedCircuit(selective_recurrence_scale=float('nan'))
