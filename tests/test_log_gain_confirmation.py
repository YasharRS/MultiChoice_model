from copy import deepcopy
import pytest
from tools.log_gain_confirmation_choices import qualification
from tools.assemble_log_gain_confirmation import canonical,checked_union
from decision.synaptic_precision import SynapticCircuit


def scopes():
    metrics=dict(choice_jsd=.1,accuracy_mae=.15,max_response_bias=.08,tie_fraction=0.,timeout_fraction=.01)
    improved={n:v*.8 for n,v in metrics.items()}
    return {n:dict(models={'reference':dict(metrics=deepcopy(metrics),choice_loss=2.),
                           'candidate':dict(metrics=deepcopy(improved),choice_loss=1.6)}) for n in ('full','new')}


def test_large_loss_gain_cannot_hide_worse_class_bias_or_omissions():
    s=scopes();assert qualification(s,'candidate')['eligible']
    for metric in ('max_response_bias','timeout_fraction'):
        x=deepcopy(s);x['full']['models']['candidate']['metrics'][metric]=1.
        assert not qualification(x,'candidate')['eligible']


def test_success_on_full_support_does_not_override_failed_new_image_complement():
    s=scopes();s['new']['models']['candidate']['choice_loss']=1.98
    assert qualification(s,'candidate')['scopes']['full']['eligible']
    assert not qualification(s,'candidate')['eligible']
    assert not qualification(scopes(),'candidate',controls=False)['eligible']


def test_unknown_or_wrong_derived_circuit_values_are_not_silently_discarded():
    p=dict(gain=16.,contrast=.25,window_ms=1000.,id='metadata',circuit=SynapticCircuit().to_dict())
    q=deepcopy(p);q['id']='different-metadata';assert canonical(p)==canonical(q)
    q['circuit']['unknown_parameter']=1.
    with pytest.raises(ValueError):canonical(q)
    q=deepcopy(p);q['circuit']['w_minus']=.2
    with pytest.raises(ValueError):canonical(q)


def test_native_union_rejects_duplicate_physical_path_even_with_distinct_logical_keys(monkeypatch):
    from tools import assemble_log_gain_confirmation as a
    setting=dict(gain=16.,contrast=.25,window_ms=1000.,id='case',circuit=SynapticCircuit().to_dict())
    path=dict(ref='owner/run',version=1,batch=1,slot=2,seed=2026110201)
    rows=[dict(index=1,repeat=r,physical_native_path=path,setting=setting) for r in range(3)]
    streams={(1,r):(r,'source',0,.68,2026110201) for r in range(3)}
    monkeypatch.setattr(a,'load_paths',lambda *args:(rows,streams))
    entry=dict(endpoint_path='unused',endpoint_sha256='unused',readout_eligible=True)
    with pytest.raises(ValueError,match='Duplicate physical'):
        checked_union([(entry,[1])],[1],{},setting,streams)
