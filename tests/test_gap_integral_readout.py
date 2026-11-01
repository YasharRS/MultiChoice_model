"""Causal population-output checks; no fitting, labels or neural simulation."""
import numpy as np
import pytest

from behavioral.research.dominance_readout import population_order
from behavioral.research.gap_integral_readout import configurations, evaluate_integral


FIELDS=('choice','tie','timeout','neural_latency_ms','confidence_rate_gap_hz',
        'crossing_time_ms','dwell_start_ms','integrated_gap_hz_s')


def policy(h=20.,area=1.):
    return next(c for c in configurations() if c['threshold_hz']==h and c['area_hz_s']==area)


def constant(clock,largest=30.,runner=20.,winner=0,replicas=1):
    rates=np.full((replicas,3,len(clock)),runner)
    rates[:,winner]=largest
    return rates


def scalar_reference(ordered,clock,configs,onset=50.):
    """Independent literal tick-by-tick implementation of the stated rule."""
    shape=(len(configs),ordered['largest'].shape[0])
    output={field:np.full(shape,np.nan) for field in FIELDS[3:]}
    output.update(choice=np.full(shape,-1,dtype=np.int16),tie=np.zeros(shape,bool),timeout=np.ones(shape,bool))
    for view,spec in enumerate(configs):
        for replica in range(shape[1]):
            start=None;leader=None;area=0.;previous_gap=0.;last_tie=None
            for i,t in enumerate(clock):
                largest=ordered['largest'][replica,i]
                gap=largest-ordered['runner_up'][replica,i]
                above=t>=onset and largest>=spec['threshold_hz']
                unique=above and gap>0
                current=int(ordered['winner'][replica,i])
                if above and gap==0:
                    if last_tie is None:last_tie=t
                else:last_tie=None
                if not unique:
                    start=None;leader=None;area=0.
                elif start is None or leader!=current:
                    start=t;leader=current;area=0.
                else:
                    area+=previous_gap*(t-clock[i-1])/1000.
                previous_gap=gap
                if (unique and t-start+1e-9>=spec['dwell_ms']
                        and area+1e-10>=spec['area_hz_s']):
                    output['choice'][view,replica]=current
                    output['timeout'][view,replica]=False
                    output['crossing_time_ms'][view,replica]=t
                    output['neural_latency_ms'][view,replica]=t-onset
                    output['confidence_rate_gap_hz'][view,replica]=gap
                    output['dwell_start_ms'][view,replica]=start
                    output['integrated_gap_hz_s'][view,replica]=area
                    break
            else:
                if last_tie is not None and clock[-1]-last_tie+1e-9>=spec['dwell_ms']:
                    output['tie'][view,replica]=True
                    output['timeout'][view,replica]=False
    return output


def compare(left,right):
    assert set(left)==set(right)==set(FIELDS)
    for field in FIELDS:
        if field in ('choice','tie','timeout'):
            np.testing.assert_array_equal(left[field],right[field],err_msg=field)
        else:
            np.testing.assert_allclose(left[field],right[field],rtol=0,atol=1e-11,equal_nan=True,err_msg=field)


def test_registered_grid_and_existing_bank_dtypes():
    configs=configurations()
    assert len(configs)==len({c['id'] for c in configs})==24
    assert {(c['threshold_hz'],c['area_hz_s']) for c in configs}=={
        (h,a) for h in (10.,20.,30.,40.) for a in (.5,1.,2.,4.,8.,16.)}
    assert all(c['rule']=='gap_integral_same_winner' and c['dwell_ms']==50.
               and c['margin_hz']==c['gate_fraction']==0. for c in configs)
    clock=np.arange(301,dtype=float)
    result=evaluate_integral(population_order(constant(clock)),clock)
    assert all(a.shape==(24,1) for a in result.values())
    assert result['choice'].dtype==np.int16
    assert result['tie'].dtype==result['timeout'].dtype==np.bool_
    assert all(result[key].dtype==np.float64 for key in FIELDS[3:])


@pytest.mark.parametrize('step',(1.,.1))
def test_hz_seconds_units_at_first_end_tick_and_zero_area_at_start(step):
    clock=np.arange(round(1800/step)+1,dtype=float)*step
    specs=[policy(20.,.5),policy(20.,1.),policy(20.,16.)]
    result=evaluate_integral(population_order(constant(clock)),clock,specs)
    np.testing.assert_allclose(result['crossing_time_ms'][:,0],(100.,150.,1650.),rtol=0,atol=1e-9)
    np.testing.assert_allclose(result['neural_latency_ms'][:,0],(50.,100.,1600.),rtol=0,atol=1e-9)
    np.testing.assert_allclose(result['integrated_gap_hz_s'][:,0],(.5,1.,16.),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(result['dwell_start_ms'][:,0],(50.,50.,50.))
    np.testing.assert_array_equal(result['confidence_rate_gap_hz'][:,0],(10.,10.,10.))
    assert not result['tie'].any() and not result['timeout'].any()


def test_left_hold_does_not_use_future_gap_or_backdate_threshold_crossing():
    clock=np.arange(301,dtype=float)
    rates=constant(clock,largest=21.,runner=20.)
    rates[:,0,150:]=120. # Instantaneous jump cannot supply the preceding interval.
    result=evaluate_integral(population_order(rates),clock,[policy(20.,.5)])
    assert result['crossing_time_ms'][0,0]==154.
    assert result['dwell_start_ms'][0,0]==50.
    assert result['integrated_gap_hz_s'][0,0]==pytest.approx(.5)


def test_activity_threshold_is_inclusive_and_dwell_cannot_be_bypassed():
    clock=np.arange(301,dtype=float)
    result=evaluate_integral(population_order(constant(clock,largest=20.,runner=10.)),clock,
                             [policy(20.,.5),policy(30.,.5)])
    assert result['crossing_time_ms'][0,0]==100.
    assert result['timeout'][1,0]
    huge=evaluate_integral(population_order(constant(clock,largest=1000.,runner=0.)),clock,[policy(20.,.5)])
    assert huge['crossing_time_ms'][0,0]==100.
    assert huge['neural_latency_ms'][0,0]==50.
    assert huge['integrated_gap_hz_s'][0,0]==pytest.approx(50.)


def test_first_eligible_sample_after_sensory_onset_has_no_prestimulus_area():
    clock=np.arange(0.,302.,2.) # Onset50 exists; previous activity is intentionally present.
    result=evaluate_integral(population_order(constant(clock)),clock,[policy(20.,1.)])
    assert result['dwell_start_ms'][0,0]==50.
    assert result['crossing_time_ms'][0,0]==150.
    offset_clock=np.arange(0.,302.,3.) # First observed post-onset tick is51.
    shifted=evaluate_integral(population_order(constant(offset_clock)),offset_clock,[policy(20.,1.)])
    assert shifted['dwell_start_ms'][0,0]==51.
    assert shifted['crossing_time_ms'][0,0]==153.
    assert shifted['neural_latency_ms'][0,0]==103.


@pytest.mark.parametrize('interruption',('winner','tie','below_threshold'))
def test_leader_change_tie_and_ineligibility_reset_entire_streak(interruption):
    clock=np.arange(601,dtype=float)
    rates=constant(clock,largest=30.,runner=20.)
    if interruption=='winner':
        rates[:,0,200:]=20.;rates[:,1,200:]=30.
        expected_winner=1;expected_start=200.
    else:
        rates[:,:,200:210]=20. if interruption=='tie' else 0.
        expected_winner=0;expected_start=210.
    result=evaluate_integral(population_order(rates),clock,[policy(20.,2.)])
    assert result['choice'][0,0]==expected_winner
    assert result['dwell_start_ms'][0,0]==expected_start
    assert result['crossing_time_ms'][0,0]==expected_start+200.
    assert result['integrated_gap_hz_s'][0,0]==pytest.approx(2.)


def test_causality_future_changes_do_not_change_a_decision_or_backdate_extension():
    clock=np.arange(501,dtype=float);rates=constant(clock)
    selected=evaluate_integral(population_order(rates),clock,[policy(20.,1.)])
    rates[:,0,151:]=0.;rates[:,1,151:]=1000.
    future=evaluate_integral(population_order(rates),clock,[policy(20.,1.)])
    compare(selected,future)
    short=evaluate_integral(population_order(rates[:,:,:100]),clock[:100],[policy(20.,.5)])
    extended=evaluate_integral(population_order(rates),clock,[policy(20.,.5)])
    assert short['timeout'][0,0] and short['choice'][0,0]==-1
    assert extended['crossing_time_ms'][0,0]==100.>=clock[100]


def test_area_shortfall_waits_for_new_end_tick_instead_of_argmax_fallback():
    clock=np.arange(1501,dtype=float);rates=constant(clock)
    result=evaluate_integral(population_order(rates),clock,[policy(20.,16.)])
    assert result['choice'][0,0]==-1 and result['timeout'][0,0] and not result['tie'][0,0]
    assert all(np.isnan(result[field][0,0]) for field in FIELDS[3:])


def test_terminal_ties_are_distinct_and_past_ties_do_not_censor_choices_or_timeouts():
    clock=np.arange(501,dtype=float);rates=np.zeros((5,3,len(clock)))
    rates[0,:,400:]=25. # Unresolved terminal tie lasting100ms.
    rates[1,:,400:]=25.;rates[1,:,451:]=0. # Past tie only; final state silent.
    rates[2,:,400:]=25.;rates[2,:,451:]=5. # Past tie only; final state belowthreshold.
    rates[3,:,50:150]=25.;rates[3,0,150:]=30.;rates[3,1:,150:]=20.
    rates[4,:,451:]=25. # Terminal tie lasting49ms, insufficientdwell.
    result=evaluate_integral(population_order(rates),clock,[policy(20.,.5)])
    np.testing.assert_array_equal(result['choice'][0],(-1,-1,-1,0,-1))
    np.testing.assert_array_equal(result['tie'][0],(True,False,False,False,False))
    np.testing.assert_array_equal(result['timeout'][0],(False,True,True,False,True))
    assert result['crossing_time_ms'][0,3]==200.
    for field in FIELDS[3:]:assert np.isnan(result[field][0,[0,1,2,4]]).all()


def test_tie_at_exact_threshold_counts_only_post_onset_and_zero_background_stays_missing():
    clock=np.arange(101,dtype=float);rates=np.zeros((3,3,len(clock)))
    rates[0]=20.;rates[2]=9.
    result=evaluate_integral(population_order(rates),clock,[policy(20.,.5)])
    np.testing.assert_array_equal(result['tie'][0],(True,False,False))
    np.testing.assert_array_equal(result['timeout'][0],(False,True,True))
    np.testing.assert_array_equal(result['choice'][0],(-1,-1,-1))
    assert np.isnan(result['neural_latency_ms']).all()
    before_end=evaluate_integral(population_order(rates[:,:,:100]),clock[:100],[policy(20.,.5)])
    assert not before_end['tie'].any() and before_end['timeout'].all()


def test_irregular_clock_and_all24_configs_match_scalar_definition():
    rng=np.random.default_rng(902)
    clock=np.cumsum(rng.choice([.1,.2,.4],size=2200))
    rates=np.zeros((4,4,len(clock)))
    # Native-like slowly varying runs include equal-leading, subthreshold, leader
    # changes and changing gaps; this exercises all registered area thresholds.
    for replica in range(4):
        for start in range(0,len(clock),rng.integers(220,480)):
            stop=min(start+340,len(clock));leader=rng.integers(4)
            baseline=rng.choice([0.,15.,25.]);gap=rng.choice([0.,3.,12.,50.,120.])
            rates[replica,:,start:stop]=baseline
            rates[replica,leader,start:stop]+=gap
    ordered=population_order(rates);specs=configurations()
    compare(evaluate_integral(ordered,clock,specs),scalar_reference(ordered,clock,specs))
    reversed_specs=specs[::-3]
    subset=evaluate_integral(ordered,clock,reversed_specs)
    full=evaluate_integral(ordered,clock,specs)
    for field in FIELDS:
        np.testing.assert_array_equal(subset[field],full[field][::-3])


@pytest.mark.parametrize('change',[
    {'threshold_hz':15.},{'area_hz_s':3.},{'dwell_ms':0.},{'margin_hz':5.},
    {'gate_fraction':.5},{'rule':'sustained_same_winner'},{'id':''},
    {'threshold_hz':True},{'area_hz_s':np.nan},{'dwell_ms':np.inf},
])
def test_unregistered_parameters_rejected(change):
    clock=np.arange(301,dtype=float);ordered=population_order(constant(clock))
    with pytest.raises(ValueError):evaluate_integral(ordered,clock,[dict(policy(),**change)])


def test_duplicate_empty_and_non_dictionary_configs_rejected():
    clock=np.arange(301,dtype=float);ordered=population_order(constant(clock))
    for specs in ([],[policy(),policy()],[None]):
        with pytest.raises(ValueError):evaluate_integral(ordered,clock,specs)


@pytest.mark.parametrize('damage',('repeated_clock','reversed_clock','nan_clock','nan_rate',
                                  'negative_rate','runner_above_largest','float_winner',
                                  'negative_winner','overflow_winner','complex_clock','complex_rate'))
def test_invalid_population_data_and_clock_rejected(damage):
    clock=np.arange(301,dtype=float);ordered=population_order(constant(clock))
    if damage=='repeated_clock':clock[100]=clock[99]
    elif damage=='reversed_clock':clock=clock[::-1]
    elif damage=='nan_clock':clock[100]=np.nan
    elif damage=='nan_rate':ordered['largest'][0,100]=np.nan
    elif damage=='negative_rate':ordered['runner_up'][0,100]=-1.
    elif damage=='runner_above_largest':ordered['runner_up'][0,100]=100.
    elif damage=='float_winner':ordered['winner']=ordered['winner'].astype(float)
    elif damage=='negative_winner':ordered['winner'][0,100]=-1
    elif damage=='overflow_winner':ordered['winner'][0,100]=32768
    elif damage=='complex_clock':clock=clock.astype(complex)
    elif damage=='complex_rate':ordered['largest']=ordered['largest'].astype(complex)
    with pytest.raises(ValueError):evaluate_integral(ordered,clock,[policy()])


@pytest.mark.parametrize('onset',(-1.,np.nan,np.inf,True,1j,'50'))
def test_invalid_sensory_onsets_rejected(onset):
    clock=np.arange(301,dtype=float);ordered=population_order(constant(clock))
    with pytest.raises(ValueError):evaluate_integral(ordered,clock,[policy()],stimulus_on_ms=onset)


def test_single_tick_paths_cannot_invent_dwell_or_area():
    clock=np.array([50.]);rates=constant(clock,replicas=2)
    rates[1]=30.
    result=evaluate_integral(population_order(rates),clock)
    assert result['timeout'].all() and not result['tie'].any()
    assert (result['choice']==-1).all() and np.isnan(result['neural_latency_ms']).all()
