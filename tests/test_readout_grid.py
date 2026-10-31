import numpy as np
import pytest
from behavioral.research.readout_grid import evaluate,configuration_grid
from behavioral.research.dominance_readout import population_order
from tools.audit_late_wang_dominance import late_rule


def test_compact_grid_exactly_replays_the_separately_implemented_causal_readout():
    rng=np.random.default_rng(0);clock=np.arange(1000)*.1;rates=rng.integers(0,700,size=(4,3,len(clock)))/12
    ordered=population_order(rates)
    configs=[dict(id=str(i),rule='causal_activity_and_dominance',threshold_hz=h,margin_hz=m,gate_fraction=g)
        for i,(h,m,g) in enumerate([(5.,1/24,0.),(25.,5.,.5),(35.,20.,1.)])]
    actual=evaluate(ordered,clock,40.,configs)
    for i,c in enumerate(configs):
        reference=late_rule(ordered,clock,threshold_hz=c['threshold_hz'],margin_hz=c['margin_hz'],gate_fraction=c['gate_fraction'],window_ms=40.)
        for key in reference:np.testing.assert_equal(actual[key][i],reference[key])


def test_true_equal_maxima_and_silence_never_create_arbitrary_choices():
    clock=np.arange(1000)*.1
    for value in (0.,40.):
        r=evaluate(population_order(np.full((2,3,len(clock)),value)),clock,40.,configuration_grid()[:5])
        assert np.all(r['choice']==-1) and r['timeout'].all() and np.isnan(r['neural_latency_ms']).all()


def test_future_rate_changes_cannot_change_an_existing_earlier_choice():
    clock=np.arange(2000)*.1;rates=np.zeros((1,3,len(clock)));rates[0,1,600:]=40.
    configs=[dict(id='causal',rule='causal_activity_and_dominance',threshold_hz=25.,margin_hz=5.,gate_fraction=0.)]
    first=evaluate(population_order(rates),clock,100.,configs)
    rates[0,2,1000:]=1000.;second=evaluate(population_order(rates),clock,100.,configs)
    for key in ('choice','crossing_time_ms','confidence_rate_gap_hz'):np.testing.assert_equal(first[key],second[key])


def test_clock_and_out_of_range_gates_fail_instead_of_clipping():
    clock=np.arange(1000)*.1;ordered=population_order(np.zeros((1,3,len(clock))))
    configs=[dict(id='x',rule='causal_activity_and_dominance',threshold_hz=25.,margin_hz=5.,gate_fraction=1.)]
    with pytest.raises(ValueError,match='exceeds'):evaluate(ordered,clock,100.,configs)
    configs[0]['margin_hz']=0.
    with pytest.raises(ValueError,match='Positive'):evaluate(ordered,clock,10.,configs)


def test_registered_grid_has240_views_not240_neural_repetitions():
    assert len(configuration_grid())==240 and len({c['id'] for c in configuration_grid()})==240
