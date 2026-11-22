"""Human-free causal Softmax input with exactly unit neuron contributions.

The only scale is a frozen task-wide output-unit conversion AFTER Softmax.
It cannot change option shares and is not a fitted per-neuron coefficient.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

ADAPTER='causal_unit_neuron_psychometric_v1'
DT_MS=.1;DURATION_MS=3000.
OBSERVATION_TICK_EDGES=np.rint(np.linspace(50.,550.,31)/DT_MS).astype(np.int64)
WIDTHS=np.diff(OBSERVATION_TICK_EDGES);LATENCY_TICKS=int(WIDTHS.max())
OUTPUT_TICK_EDGES=OBSERVATION_TICK_EDGES+LATENCY_TICKS
SECONDS=WIDTHS*DT_MS/1000


def events_from_neurons(first_bin,pools_path,*,checkpoint_sha256,activation_sha256):
    first=np.asarray(first_bin)
    if first.ndim!=2 or first.shape[1]!=90000 or first.dtype!=np.uint8 or np.any(first>30):
        raise ValueError('Expected original uint8 first-event bins[image,90000],0=silence,1..30=first event.')
    with np.load(pools_path,allow_pickle=False) as z:
        if z['checkpoint_sha256'].item()!=checkpoint_sha256 or z['activation_sha256'].item()!=activation_sha256:
            raise ValueError('Conv3 checkpoint/activation identity differs.')
        if not z['all_neuron_coefficients_one'].item() or not z['bias_is_zero'].item() or z['nominal_noise_required'].item():
            raise ValueError('Only unit coefficients,zero bias and shared noise-independent pools are supported.')
        if float(z['softmax_temperature'])!=1. or bool(z['fitted_continuous_coefficients']):raise ValueError('A fitted coefficient or temperature was supplied.')
        result=np.zeros((len(first),30,len(z['classes'])),np.int32)
        for c,name in enumerate(z['classes']):
            ids=z[f'{name}_neuron_ids_0']
            if not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0) or np.any(ids>=90000) or len(ids)!=len(np.unique(ids)):
                raise ValueError('Invalid or repeated physical neuron in an option pool.')
            values=first[:,ids]
            for b in range(1,31):result[:,b-1,c]=(values==b).sum(axis=1)
    return result


def prefix_probability(events):
    e=np.asarray(events)
    if e.ndim!=3 or e.shape[1]!=30 or e.shape[2] not in (3,4) or not np.issubdtype(e.dtype,np.integer) or np.any(e<0):
        raise ValueError('Unit events must be nonnegative integer counts[image,30,3-or-4].')
    s=np.cumsum(e,axis=1,dtype=np.int64).astype(np.float64);s-=s.max(axis=2,keepdims=True)
    p=np.exp(s);return p/p.sum(axis=2,keepdims=True)


def rates_from_events(events,*,output_unit_gain,dose_scale=1.):
    if any(np.ndim(v) or not np.isfinite(v) or v<=0 for v in (output_unit_gain,dose_scale)):
        raise ValueError('Positive task-wide scalar gains are required.')
    p=prefix_probability(events);e=np.asarray(events)
    rates=float(output_unit_gain)*float(dose_scale)*e.sum(axis=2)[:,:,None]*p/SECONDS[None,:,None]
    if not np.isfinite(rates).all() or np.any(rates*DT_MS/1000>1):raise ValueError('Native source probability outside domain; no clipping.')
    return rates


def load_capsule(path):
    with np.load(path,allow_pickle=False) as z:cap={key:z[key] for key in z.files}
    if cap['rate_adapter'].item()!=ADAPTER:raise ValueError('Use the unit-neuron causal capsule.')
    prefix_probability(cap['unit_first_event_by_bin'])
    if not bool(cap['all_neuron_coefficients_one']) or not bool(cap['bias_is_zero']) or bool(cap['nominal_noise_required']):raise ValueError('Unexpected non-unit readout.')
    return cap


def bin_rates(capsule,image_indices,*,dose_scale=1.):
    ids=np.asarray(image_indices);e=capsule['unit_first_event_by_bin']
    if ids.ndim!=1 or not len(ids) or not np.issubdtype(ids.dtype,np.integer) or np.any(ids < -1) or np.any(ids>=len(e)):
        raise ValueError('Use integer image IDs; -1 is silent padding.')
    rates=rates_from_events(e[np.maximum(ids,0)],output_unit_gain=float(capsule['task_output_unit_gain']),dose_scale=dose_scale)
    rates[ids<0]=0.;return rates


def materialize_schedule(capsule,image_indices,*,dose_scale=1.):
    rates=bin_rates(capsule,image_indices,dose_scale=dose_scale)
    values=np.zeros((round(DURATION_MS/DT_MS),len(rates),rates.shape[2]))
    for b,(left,right) in enumerate(zip(OUTPUT_TICK_EDGES[:-1],OUTPUT_TICK_EDGES[1:])):values[left:right]=rates[:,b]
    return values


def main():
    parser=ArgumentParser();parser.add_argument('--capsule',type=Path,required=True);parser.add_argument('--indices',type=int,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--dose-scale',type=float,default=1.)
    a=parser.parse_args();cap=load_capsule(a.capsule);values=materialize_schedule(cap,a.indices,dose_scale=a.dose_scale)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,rates_hz=values,image_indices_0=np.array(a.indices),dt_ms=np.array(DT_MS),
        rate_adapter=np.array(ADAPTER),observation_tick_edges=OBSERVATION_TICK_EDGES,output_tick_edges=OUTPUT_TICK_EDGES,
        all_neuron_coefficients_one=np.array(True),Gaussian_sigma_hz=np.array(0.),already_physical_Hz=np.array(True),
        requires_additional_scaling=np.array(False),task_output_unit_gain=cap['task_output_unit_gain'])


if __name__=='__main__':main()
