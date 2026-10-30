"""Joint sensory/intrinsic candidates; every outcome needs full spiking truth.

Six genuine Wang parameters vary within a predeclared local physiological trust
region. Gain is log-scaled; contrast/window are registered discrete choices.
Connector weights/scales never change during this search. The case category is
a TRAIN-qualified hypothesis, not an image-specific or noise-specific setting.
"""
from __future__ import annotations
import numpy as np
from behavioral.pilot.protocol import contrast
from .extended_plan import PARAMETER_ORDER
from decision.extended import ExtendedCircuit

BOUNDS=np.array([[1.50,1.75],[.90,1.15],[85.,125.],[.98,1.08],[.85,1.10],[15.,25.]])
GAINS=(4.,24.)
CONTRASTS=(1.,1.5,2.,3.)
WINDOWS=(250,500,1000,1500)


def decode(unit,cases,index):
    unit=np.asarray(unit,dtype=float)
    if unit.shape!=(10,) or not np.isfinite(unit).all() or np.any((unit<0)|(unit>=1)) or not cases:raise ValueError('Finite ten-dimensional Sobol point and registered connector cases required')
    circuit=ExtendedCircuit(**dict(zip(PARAMETER_ORDER,BOUNDS[:,0]+unit[:6]*(BOUNDS[:,1]-BOUNDS[:,0]))))
    return dict(id=f'joint-{index:02d}',circuit=circuit.to_dict(),gain=float(np.exp(np.log(GAINS[0])+unit[6]*np.log(GAINS[1]/GAINS[0]))),
        contrast=CONTRASTS[min(3,int(unit[7]*4))],window_ms=WINDOWS[min(3,int(unit[8]*4))],
        evidence_case=cases[min(len(cases)-1,int(unit[9]*len(cases)))],proposal='joint_local_trust_region_Sobol',sobol_unit=unit.tolist())


def features(candidate,cases):
    p=ExtendedCircuit.from_dict(candidate['circuit']);v=np.array([getattr(p,k) for k in PARAMETER_ORDER])
    if np.any(v<BOUNDS[:,0]) or np.any(v>BOUNDS[:,1]):raise ValueError('Circuit outside the registered joint trust region')
    if candidate['contrast'] not in CONTRASTS or candidate['window_ms'] not in WINDOWS or candidate['evidence_case'] not in cases:raise ValueError('Unknown joint categorical setting')
    if not GAINS[0]<=candidate['gain']<=GAINS[1]:raise ValueError('Gain outside the registered search range')
    return np.r_[(v-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]),
        np.log(candidate['gain']/GAINS[0])/np.log(GAINS[1]/GAINS[0]),
        (candidate['contrast']-1)/2,np.log(candidate['window_ms']/250)/np.log(6),
        [float(name==candidate['evidence_case']) for name in cases]]


def rate_constraint(capsule,candidate):
    name=candidate['evidence_case'];gain=capsule.gain_hz(name,candidate['gain']);maximum=0.
    # Labels and choices do not enter this technical domain check. It neither
    # clips a schedule nor changes the global clean-TRAIN normalization.
    for array in capsule.arrays[name].values():
        maximum=max(maximum,float(contrast(array,candidate['contrast']).max())*gain)
    return dict(valid=maximum*.0001<=1,maximum_rate_hz=maximum,maximum_step_probability=maximum*.0001,
        all_clean_noisy_rows_checked=True,labels_used=False,clipping=False)


def initial(capsule,count=8):
    from scipy.stats import qmc
    if not 1<=count<=8:raise ValueError('At most eight initial Sobol candidates')
    cases=sorted(capsule.cases);pool=qmc.Sobol(10,scramble=True,seed=0).random_base2(12);result=[];rejected=[]
    for i,point in enumerate(pool):
        # Stratify only the connector category; numeric dimensions remain the
        # fixed Sobol stream. Invalid rates are explicit rejections, not clips.
        point=point.copy();point[9]=(len(result)%len(cases)+.5)/len(cases)
        candidate=decode(point,cases,len(result));domain=rate_constraint(capsule,candidate)
        if not domain['valid']:
            rejected.append(dict(sobol_index=i,case=candidate['evidence_case'],constraint=domain));continue
        candidate.update(sobol_index=i,rate_constraint=domain);result.append(candidate)
        if len(result)==count:return result,rejected
    raise ValueError('Unable to find registered valid initial rates; no GPU submission')
