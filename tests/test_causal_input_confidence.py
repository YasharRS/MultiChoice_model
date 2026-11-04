from copy import deepcopy
import numpy as np
import pytest
from tools.audit_causal_input_confidence import causal_strength,screen_records,verify_mean_metadata


def test_confidence_input_strength_uses_only_strictly_available_past_and_real_zero():
    e=np.ones((30,4));latency=.2
    assert causal_strength(e,latency,8.)==pytest.approx(np.log1p(32.))
    changed=e.copy();changed[6:]=100000.
    assert causal_strength(changed,latency,8.)==causal_strength(e,latency,8.)
    assert causal_strength(np.zeros_like(e),.4,8.)==0.
    assert causal_strength(e,0.,8.)==0.
    with pytest.raises(ValueError):causal_strength(-e,.2,8.)


def test_source_cv_can_detect_new_information_without_splitting_noise_variants():
    rng=np.random.default_rng(0);rows=[]
    for label in range(3):
        for source in range(10):
            for noise in (.68,.74,.80,.86,.92):
                x=rng.normal(size=3)
                rows.append(dict(label=label,source_id=f'c{label}s{source}',noise_level=noise,x=x.tolist(),human_C=50+4*x[2]))
    result=screen_records(rows)
    assert result['relative_MSE_gain']>.9 and result['eligible_for_future_registered_confidence_model']
    for fold in result['folds']:
        assert not set(fold['held_sources'])&set(fold['models'][0]['train_source_ids'])
        assert len(fold['held_sources'])==6
    # Alter only an inner held source's outcomes. Its fitted coefficients and
    # normalization in that fold remain byte-exact; no tuning uses those rows.
    f=result['folds'][0];changed=deepcopy(rows)
    for r in changed:
        if r['source_id'] in f['held_sources']:r['human_C']+=17.
    again=screen_records(changed)['folds'][0]
    assert f['models']==again['models'] and f['scales']==again['scales']


def test_input_mean_serializer_audit_and_strict_past_feature_match_actual_Hz_program():
    from bridge.schedule import construct_schedule
    e=(np.arange(1,121,dtype=float).reshape(30,4)/121.)**2;gain=8.
    program=construct_schedule(e[None],gain,offset_ms=1050.)
    assert verify_mean_metadata(e,gain,e.mean(axis=0)*gain)=='uniform30bin_summary'
    assert verify_mean_metadata(e,gain,program[500:10500,0].mean(axis=0))=='physical10000tick_summary'
    for tick in [1,333,334,1801,9999,10000,12000]:
        end=min(tick,10000);actual=np.log1p(program[500:500+end,0].sum(axis=1).mean())
        assert causal_strength(e,tick/10000.,gain)==pytest.approx(actual,abs=1e-12)
    with pytest.raises(ValueError,match='Neither'):verify_mean_metadata(e,gain,e.mean(axis=0)*gain+.01)
