"""Recount the fixed readout floor on the paired K3 ownTRAIN native paths."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import prepare,read,bind,bound
from behavioral.research.case_locked_readout import apply_policy
from tools.kaggle_parallel_vision import write_json


def diagnose(registration,output):
    if Path(output).exists():raise FileExistsError('Preserve diagnostics')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);s=bound(reg['measurement'])
    if reg['source']!=bind(__file__) or reg['held_outcomes_used']:raise ValueError('Fixed ownTRAIN diagnostic required')
    d=prepare(reg['objective']['path'],s['native_bank']['path'],s['reference_bank']['path'],'3class',s['parameter_key'])
    spec=d['entry']['decision_readout'] if 'decision_readout' in d['entry'] else dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    candidate=d['entry']['candidate'];window=candidate['window_ms']
    if spec!=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25) or window!=1000:
        raise ValueError('This diagnostic owns only the current exact K3 readout')
    floor=(spec['gate_fraction']*window+spec['dwell_ms'])/1000
    # Analytic clock fixture, not a neural simulation or behavioral sample.
    clock=np.arange(30001)*.1;rates=np.zeros((1,3,len(clock)));rates[:,0]=30
    fixture=apply_policy(rates,clock,spec,window_ms=window)
    np.testing.assert_allclose(fixture['neural_latency_ms']/1000,[floor],rtol=0,atol=1e-12)
    arms={}
    for arm,key in (('candidate','rows'),('reference','reference')):
        rows=d[key];unique=[r for r in rows if r['choice']>=0];lat=np.array([r['L_s'] for r in unique])
        if np.any(lat<floor-1e-12):raise ValueError('Native decision predates its causal gate/dwell')
        cells=[]
        for noise,label in sorted({(r['noise_level'],r['label']) for r in rows}):
            original=[r for r in rows if (r['noise_level'],r['label'])==(noise,label)]
            x=np.array([r['L_s'] for r in original if r['choice']>=0]);at=int(np.isclose(x,floor,rtol=0,atol=1e-12).sum())
            cells.append(dict(noise=noise,label=label,original_paths=len(original),unique_choices=len(x),at_floor=at,
                floor_fraction_of_unique=at/len(x) if len(x) else None,mean_neural_latency_s=float(x.mean()) if len(x) else None))
        at=int(np.isclose(lat,floor,rtol=0,atol=1e-12).sum())
        arms[arm]=dict(original_paths=len(rows),unique_choices=len(lat),at_floor=at,floor_fraction_of_unique=at/len(lat),
            cells=cells,latency_quantiles_s=np.quantile(lat,[0,.25,.5,.75,1]).tolist())
    result=dict(schema='actual_fixed_K3_readout_floor_diagnostic_v1',status='completed_ownTRAIN_clock_diagnostic',registration=bind(registration),
        original_TRAIN_signature=d['fold']['train_signature'],neural_readout_floor_s=floor,
        floor_derivation='Availability.25*1000ms plus causal same-winner dwell50ms; latency relative to sensory onset50ms.',
        analytic_clock_fixture_not_a_neural_path=True,arms=arms,
        neural_latency_not_human_DT_or_RT=True,observer_or_neuron_refit=False,new_fits=0,new_native_paths=0,
        held_human_outcomes_read=False,setting_selected=False,original_acceptance_changed=False,
        interpretation='A readout-imposed floor can limit sensitivity of neural latency to intrinsic parameter changes. This is not proof that a different gate improves choices/times/confidence; previous negative readout studies must be respected.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();v=diagnose(a.registration,a.output);print(json.dumps(dict(status=v['status'],floor_s=v['neural_readout_floor_s'],arms={n:{k:s[k] for k in ('original_paths','unique_choices','at_floor','floor_fraction_of_unique')} for n,s in v['arms'].items()})))
