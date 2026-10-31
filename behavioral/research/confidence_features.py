"""Causal multichoice confidence measurements from real Wang population counts.

These are measurements, not posterior probabilities or calibrated confidence.
The Roshan rate gap remains the reference. Relative gap and concentration use
the same decision tick and change neither input, choice nor neural latency.
"""
import math
import numpy as np


def at_choice(counts,time_ms,row,*,dt_ms=.1,window_ms=50.,pool_size=240):
    fields=('gap_hz','relative_gap','rate_concentration','winner_hz','runner_hz','rate_sum_hz')
    if row['choice']<0:return dict.fromkeys(fields,None)
    counts=np.asarray(counts);clock=np.asarray(time_ms,float);choice=int(row['choice'])
    if (counts.ndim!=2 or counts.shape[0]<2 or clock.shape!=(counts.shape[1],) or not 0<=choice<counts.shape[0]
            or not np.isfinite([dt_ms,window_ms]).all() or dt_ms<=0 or window_ms<=0 or pool_size<=0):
        raise ValueError('Physical population counts, clock and valid saved choice required')
    width=round(window_ms/dt_ms);when=50.+1000*row['L_s'];tick=round(when/dt_ms)
    if (width<1 or not math.isclose(width*dt_ms,window_ms,abs_tol=1e-9) or not 0<=tick<len(clock)
            or not np.isfinite(when) or not math.isclose(clock[tick],when,abs_tol=1e-7)):
        raise ValueError('Saved decision must lie on the actual simulation clock')
    past=counts[:,max(0,tick-width+1):tick+1]
    if not np.isfinite(past).all() or np.any(past<0) or np.any(past!=np.floor(past)):
        raise ValueError('Actual nonnegative spike counts are required')
    rates=past.sum(axis=1,dtype=np.float64)/(pool_size*window_ms/1000)
    winner=float(rates[choice]);runner=float(np.delete(rates,choice).max());gap=winner-runner;total=float(rates.sum())
    if (gap<=0 or total<=0 or row['gap_hz'] is None or not math.isclose(gap,row['gap_hz'],abs_tol=1e-8,rel_tol=1e-10)):
        raise ValueError('Reconstructed rates do not reproduce the saved unique choice/gap')
    p=rates/total;positive=p>0;entropy=-float(np.sum(p[positive]*np.log(p[positive])))
    concentration=1-entropy/np.log(len(rates))
    if not -1e-12<=concentration<=1+1e-12:raise ValueError('Invalid normalized population-rate concentration')
    return dict(gap_hz=float(gap),relative_gap=float(gap/(winner+runner)),rate_concentration=float(concentration),
                winner_hz=winner,runner_hz=runner,rate_sum_hz=total)
