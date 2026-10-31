"""Measure readout-induced timing/gap concentration without changing outputs."""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints


def support(rows,gate_s,margin_hz=None):
    if not rows or not np.isfinite(gate_s) or gate_s<0:raise ValueError('Actual native rows and a finite availability gate required')
    valid=[r for r in rows if r['choice']>=0]
    if not valid:return dict(native_paths=len(rows),unique_choices=0,at_gate_fraction=None)
    latency=np.array([r['L_s'] for r in valid],float);gap=np.array([r['gap_hz'] for r in valid],float)
    if not np.isfinite(latency).all() or not np.isfinite(gap).all() or np.any(latency<gate_s-.00005) or np.any(gap<0):
        raise ValueError('Saved valid choices violate their clock/gap metadata')
    at_gate=np.abs(latency-gate_s)<=.00005
    images=defaultdict(list)
    for r in valid:images[r['source_id'],r['noise_level']].append(float(r['L_s']))
    return dict(native_paths=len(rows),unique_choices=len(valid),ties=sum(bool(r['tie']) for r in rows),timeouts=sum(bool(r['timeout']) for r in rows),
        gate_latency_s=gate_s,at_gate_count=int(at_gate.sum()),at_gate_fraction=float(at_gate.mean()),
        latency_distinct_values=len(np.unique(np.round(latency,7))),latency_s_quantiles=np.quantile(latency,[.05,.25,.5,.75,.95]).tolist(),
        images_with_unique_choices=len(images),images_with_constant_native_latency=int(sum(np.ptp(v)<.00005 for v in images.values())),
        gap_hz_quantiles=np.quantile(gap,[.05,.25,.5,.75,.95]).tolist(),gap_distinct_values=len(np.unique(np.round(gap,7))),
        fraction_within_half_hz_of_dominance_margin=None if margin_hz is None else float(np.mean((gap>=margin_hz-1e-8)&(gap<=margin_hz+.5))),
        interpretation='Gate mass is imposed by the availability policy and is not an unconstrained neural first-passage time. Missing choices have no imputed latency or confidence.')


def run(bank_path,output):
    bank_path,output=map(Path,(bank_path,output))
    if output.exists():raise FileExistsError('Preserve every concentration audit')
    bank=read(bank_path)
    if bank.get('schema')!='robust_wang_full_repeated_bank_v1' or bank.get('status')!='verified' or len(bank['jobs'])!=1:
        raise ValueError('Complete independently verified full-image repeated native bank required')
    entry=bank['jobs'][0]
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Native responses changed')
    rows=[r for r in read_endpoints(entry['endpoint_path']) if r['noise_level']>0]
    setting=entry['locked_candidate'];gate_s=setting['window_ms']*entry['decision_readout']['gate_fraction']/1000
    result=dict(schema='native_readout_support_audit_v1',task=entry['task'],source_bank_sha256=sha(bank_path),
        endpoint_sha256=entry['endpoint_sha256'],decision_readout=entry['decision_readout'],setting=setting,
        overall=support(rows,gate_s,setting.get('readout_margin_hz')),
        by_noise={str(n):support([r for r in rows if r['noise_level']==n],gate_s,setting.get('readout_margin_hz')) for n in sorted({r['noise_level'] for r in rows})},
        new_neural_simulations=0,new_human_fits=0,original_readout_unchanged=True,goal_achieved=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank-path',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();r=run(a.bank_path,a.output);print(json.dumps(dict(task=r['task'],overall=r['overall'])))
