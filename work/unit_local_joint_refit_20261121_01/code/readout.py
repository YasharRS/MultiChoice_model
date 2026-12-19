"""Exact causal absolute-rate first-crossing bank, for offline threshold fitting."""
import numpy as np


def prepare(counts):
    counts=np.asarray(counts)
    assert counts.ndim==3 and np.issubdtype(counts.dtype,np.integer) and counts.min()>=0
    window=np.cumsum(counts,axis=-1,dtype=np.int32)
    window[...,500:]-=window[...,:-500].copy()
    winner=window.argmax(axis=1).astype(np.int16);ordered=np.sort(window,axis=1)
    maximum=ordered[:,-1];runner=ordered[:,-2];banks=[]
    for slot in range(len(counts)):
        level=np.maximum.accumulate(maximum[slot,500:]);positions=np.r_[0,np.flatnonzero(np.diff(level)>0)+1]+500
        banks.append(dict(level=level[positions-500],tick=positions,winner=winner[slot,positions],
            runner=runner[slot,positions],pre_max=int(maximum[slot,:500].max()),peak=int(maximum[slot].max())))
    return banks


def decode(banks,threshold_counts,pool_size):
    thresholds=np.asarray(threshold_counts,dtype=np.int64);m=len(thresholds);b=len(banks)
    assert np.all(thresholds>0)
    result=dict(choice=np.full((m,b),-1,np.int16),neural_latency_ms=np.full((m,b),np.nan),
        crossing_time_ms=np.full((m,b),np.nan),timeout=np.ones((m,b),bool),tie=np.zeros((m,b),bool),
        pre_stimulus_crossing=np.zeros((m,b),bool),confidence_rate_gap_hz=np.full((m,b),np.nan))
    for slot,bank in enumerate(banks):
        ix=np.searchsorted(bank['level'],thresholds,side='right');active=np.flatnonzero(ix<len(bank['level']))
        hit=ix[active];tied=bank['runner'][hit]>thresholds[active];unique=active[~tied]
        result['timeout'][active,slot]=False;result['tie'][active,slot]=tied
        result['crossing_time_ms'][active,slot]=bank['tick'][hit]*.1
        result['neural_latency_ms'][active,slot]=(bank['tick'][hit]-500)*.1
        result['choice'][unique,slot]=bank['winner'][ix[unique]]
        result['confidence_rate_gap_hz'][unique,slot]=(bank['level'][ix[unique]]-bank['runner'][ix[unique]])/(pool_size*.05)
        result['pre_stimulus_crossing'][:,slot]=bank['pre_max']>thresholds
    return result


def synthetic_check(source):
    import importlib.util
    spec=importlib.util.spec_from_file_location('original_causal_readout',source)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rng=np.random.default_rng(2026112190);counts=rng.poisson(.03,(8,4,1200)).astype(np.uint16)
    counts[0]=0;counts[1,:,510]=5;counts[2,2,700]=20
    banks=prepare(counts);thresholds=np.array([1,2,3,5,10,20,40]);actual=decode(banks,thresholds,480)
    rates=old.causal_rates(counts,pool_size=480);times=np.arange(1200)*.1
    for i,value in enumerate(thresholds):
        expected=old.threshold_readout(rates,times,threshold_hz=value/24,stimulus_on_ms=50)
        for key in actual:
            if actual[key].dtype==bool or key=='choice':np.testing.assert_array_equal(actual[key][i],expected[key])
            else:np.testing.assert_allclose(actual[key][i],expected[key],rtol=0,atol=1e-12,equal_nan=True)
    return dict(status='passed',thresholds=thresholds.tolist(),trials=8,matched_original_first_strict_crossing=True)
