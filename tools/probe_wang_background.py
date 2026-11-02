"""Short actual-Brian CPU check of a new background-drive parameter block.

Two full 2000-neuron circuits use different background coefficients in the same
network. Count actual external spikes and compare them to the implemented
Bernoulli source on the fixed .1ms grid. No image, human fit, replacement of the
GPU experiment or long-duration technical eligibility is claimed here.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from decision.config import WangConfig
from decision.extended import ExtendedCircuit,build_extended_network
from decision.inputs import RateSchedule
from behavioral.pilot.common import sha,write

SCALES=(.975,1.025)


def check_count(actual,rates,steps,dt_ms):
    probability=np.asarray(rates)*dt_ms/1000.
    mean=float(steps*probability.sum())
    variance=float(steps*(probability*(1-probability)).sum())
    z=(float(np.sum(actual))-mean)/np.sqrt(variance)
    return dict(actual_spikes=int(np.sum(actual)),expected_spikes=mean,
        binomial_variance=variance,standardized_difference=float(z),passed=bool(abs(z)<6.))


def run(output):
    import brian2 as br
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every probe and its provenance')
    output.mkdir(parents=True)
    tick=time.monotonic()
    report=dict(schema='short_native_background_rate_CPU_probe_v1',status='running',
        registered_scales=list(SCALES),duration_ms=100.,dt_ms=.1,full_neurons_per_replica=2000,
        replicas=2,backend='numpy',tasks={},GPU_qualified=False,human_fit_accepted=False,
        actual_neural_paths_used_for_human_fit=0,long_background_eligibility_test=False,
        circuit_equations_changed=False,new_human_fits=0,
        source_hashes={n:sha(ROOT/n) for n in ('decision/config.py','decision/model.py','decision/tunable.py',
            'decision/extended.py','decision/inputs.py','tools/probe_wang_background.py')})
    for k in (3,4):
        cfg=WangConfig(k,batch_size=2,duration_ms=100,stim_on_ms=50,stim_off_ms=90,seed=2026110203)
        model=build_extended_network(cfg,backend='numpy',stimulus_rates_hz=RateSchedule(np.zeros((1000,2,k))))
        parameters=[ExtendedCircuit(background_scale=s) for s in SCALES]
        model.set_parameters(parameters)
        external_e=model.objects['background_e'];external_i=model.objects['background_i']
        e_rates=np.asarray(external_e.rates[:]/br.Hz).copy()
        i_rates=np.asarray(external_i.rates[:]/br.Hz).copy()
        e_expected=np.concatenate([np.where(np.arange(1600)<k*240,2392.,2400.)*s for s in SCALES])
        i_expected=np.concatenate([np.full(400,2400.*s) for s in SCALES])
        np.testing.assert_array_equal(e_rates,e_expected)
        np.testing.assert_array_equal(i_rates,i_expected)
        me=br.SpikeMonitor(external_e,record=False)
        mi=br.SpikeMonitor(external_i,record=False)
        model.network.add(me,mi)
        model.run()
        e_counts=np.asarray(me.count[:]).copy();i_counts=np.asarray(mi.count[:]).copy()
        checks=[]
        for slot,scale in enumerate(SCALES):
            checks.append(dict(slot=slot,background_scale=scale,
                excitatory=check_count(e_counts[slot*1600:(slot+1)*1600],e_rates[slot*1600:(slot+1)*1600],1000,.1),
                inhibitory=check_count(i_counts[slot*400:(slot+1)*400],i_rates[slot*400:(slot+1)*400],1000,.1)))
        v_e=np.asarray(model.E.V[:]/br.mV);v_i=np.asarray(model.I.V[:]/br.mV)
        assert np.isfinite(v_e).all() and np.isfinite(v_i).all()
        assert all(c[p]['passed'] for c in checks for p in ('excitatory','inhibitory'))
        file=output/f'K{k}_external_counts.npz'
        np.savez_compressed(file,scales=np.array(SCALES),e_rates_hz=e_rates,i_rates_hz=i_rates,
            e_external_spike_counts=e_counts,i_external_spike_counts=i_counts,e_final_V_mV=v_e,i_final_V_mV=v_i)
        report['tasks'][str(k)]=dict(config=cfg.to_dict(),rate_arrays_exact=True,actual_external_spike_counts=checks,
            voltage_finite=True,artifact=dict(path=str(file),sha256=sha(file)))
        write(output/'report.json',report)
    report.update(status='passed_short_CPU_source_statistics_only',recorded_at=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-tick,
        interpretation='Background coefficient changes actual E/I external rate sources. It changes both drive and native variance; this is not a pure variance or sensory-noise manipulation. CPU statistics do not establish CUDA parity, three-second false-crossing eligibility or better human fit.')
    write(output/'report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();r=run(a.output)
    print(json.dumps(dict(status=r['status'],elapsed_seconds=r['elapsed_seconds'])))
