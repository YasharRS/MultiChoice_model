"""Measured support for the chosen population after its original decision.

Choices and neural latencies never change. Negative support is explicitly
rectified, not converted into a new choice. Reads at the simulation boundary
are flagged with their actual effective delay; missing decisions stay missing.
"""
from __future__ import annotations
import numpy as np

DELAYS_MS=(0.,50.,100.,200.,400.)


def margins(rates,time_ms,rows,delay_ms):
    if delay_ms not in DELAYS_MS:raise ValueError('Unregistered confidence readout delay')
    rates=np.asarray(rates);time_ms=np.asarray(time_ms);result=[]
    for row in rows:
        if row['choice']<0:
            result.append(dict(gap_hz=None,chosen_rate_hz=None,competitor_rate_hz=None,effective_delay_ms=None,truncated=False));continue
        slot=row['slot'];choice=row['choice'];crossing=50+row['L_s']*1000
        index=int(np.rint(crossing/.1))
        if not 0<=index<len(time_ms) or abs(time_ms[index]-crossing)>1e-7:raise ValueError('Decision is not on the saved native clock')
        target=min(len(time_ms)-1,index+int(np.rint(delay_ms/.1)));value=rates[slot,:,target]
        chosen=float(value[choice]);other=float(np.max(np.delete(value,choice)));gap=max(0.,chosen-other)
        if delay_ms==0 and not np.isclose(gap,row['gap_hz'],rtol=1e-10,atol=1e-8):raise ValueError('Zero-delay confidence does not reproduce its original rate gap')
        result.append(dict(gap_hz=gap,chosen_rate_hz=chosen,competitor_rate_hz=other,
            effective_delay_ms=float(time_ms[target]-time_ms[index]),truncated=bool(target<index+int(np.rint(delay_ms/.1)))))
    return result
