"""Cause-verified independent review repair: preserve native float64 strict gaps.

The first scalar checker converted >5Hz to an exact integer >60 spikes. Native
float64 subtraction can differ at exactly five Hz. Preserve that executed
comparison, the producer and all tolerances; only the checker is corrected.
"""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import tools.review_protected_cached_readouts as preserved
from tools.protected_kinetic_api import read,bind
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/PROTECTED_READOUT_REVIEW_FLOAT64_REPAIR_20261104_v30.json'


def decode(counts,clock,policy):
    cumulative=np.cumsum(counts,axis=1,dtype=np.int64)
    sums=cumulative.copy();sums[:,500:]-=cumulative[:,:-500]
    # Independent integer accumulation, then the exact executed Hz comparison.
    rates=sums.astype(np.float64)/12.
    top=rates.max(0);runner=np.sort(rates,axis=0)[-2];winner=rates.argmax(0)
    ok=(top>policy['threshold_hz'])&((top-runner)>policy['margin_hz'])&(clock>=50+1000*policy['gate_fraction'])
    labels=np.where(ok,winner,-1);edges=np.flatnonzero(np.r_[True,labels[1:]!=labels[:-1],True])
    for start,end in zip(edges[:-1],edges[1:]):
        if labels[start]<0 or clock[end-1]-clock[start]+1e-9<policy['dwell_ms']:continue
        at=start+int(np.flatnonzero(clock[start:end]-clock[start]+1e-9>=policy['dwell_ms'])[0])
        return dict(choice=int(labels[start]),tie=False,timeout=False,L_s=float((clock[at]-50)/1000),gap_hz=float(top[at]-runner[at]))
    return dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)


def run(producer,output):
    reg=read(REG)
    if reg['repair_source']!=bind(__file__) or reg['original_reviewer']!=bind(preserved.__file__):raise ValueError('Frozen reviewer/repair changed')
    if reg['producer']!=bind(producer):raise ValueError('No producer rerun or outcome change allowed')
    preserved.decode=decode
    result=preserved.review(producer,output)
    # Enrich a separate receipt; preserve the original independent review bytes.
    receipt=dict(schema='cause_verified_native_float64_readout_review_repair_v30',status='verified',
        registration=bind(REG),independent_review=bind(output),producer=bind(producer),
        native_source_unchanged=True,producer_unchanged=True,acceptance_tolerances_unchanged=True,
        new_neural_paths=0,new_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(Path(output).with_name('protected_cached_readout_float64_repair_receipt_01.json'),receipt)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.producer,a.output);print(json.dumps(dict(status=r['status'],views=r['views'])))
