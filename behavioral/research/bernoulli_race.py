"""Simpler temporal comparator: independent Bernoulli spike counters.

This is not a reduced or full Wang circuit, and not an exact reproduction of
LBA/LCA papers. Each class counts its own positive sensory events until a
common integer bound. No leak, recurrent inhibition, background, forced final
choice or additional Gaussian noise. A geometric event-skipping algorithm is
exact for piecewise-constant independent Bernoulli trials on the0.1ms clock.
"""
from dataclasses import dataclass
import numpy as np

DT_MS=.1
WINDOW_TICKS=500
MAX_BOUND=128
NO_EVENT=30001

@dataclass(frozen=True)
class RaceSetting:
    gain:float
    contrast:float
    bound:int
    def __post_init__(self):
        if (not np.isfinite(self.gain) or self.gain<=0 or not np.isfinite(self.contrast)
            or not 1/16<=self.contrast<=1 or type(self.bound) is not int or not 1<=self.bound<=MAX_BOUND):
            raise ValueError('Explicit positive gain, registered compression and integer count bound required')

def bin_edges():return np.rint(np.linspace(500,10500,31)).astype(np.int32)

def stream_template(k,repeats=3,seed=2026110307):
    if k not in (3,4) or repeats not in (3,10):raise ValueError('Registered task/repetition count')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,k]))).random((repeats,20,30,k,MAX_BOUND))

def event_ticks(probabilities,uniforms,bound,edges):
    """Return only the first B events of every independent counter.

Censoring waiting times beyond a bin's end is exact and never clips a rate.
Uniform prefixes are shared across bounds/conditions. Memorylessness permits
independent random uniforms in the next constant-rate bin.
"""
    p=np.asarray(probabilities,float);u=np.asarray(uniforms,float);edges=np.asarray(edges)
    if p.ndim!=3 or u.shape!=(*p.shape,u.shape[-1]) or u.shape[-1]<bound or type(bound) is not int or not 1<=bound<=MAX_BOUND:
        raise ValueError('Counter/probability/random-stream geometry differs')
    if (not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isfinite(u).all() or np.any((u<0)|(u>=1))):raise ValueError('Bernoulli domain error; no clipping')
    if edges.shape!=(p.shape[1]+1,) or edges.dtype.kind not in 'iu' or np.any(np.diff(edges)<=0) or edges[0]<0 or edges[-1]>30000:raise ValueError('Integer clock/bin boundaries required')
    n,_,k=p.shape;times=np.full((n,k,bound),NO_EVENT,np.int32);count=np.zeros((n,k),np.int32);offset=np.arange(bound)
    for b,width in enumerate(np.diff(edges)):
        if np.all(count==bound):break
        with np.errstate(divide='ignore',invalid='ignore'):
            waiting=np.floor(np.log1p(-u[:,b,:,:bound])/np.log1p(-p[:,b,:,None]))+1.
        waiting=np.where(p[:,b,:,None]==0,width+1,waiting)
        # Waiting longer than this bin cannot yield an observed event in it.
        steps=np.minimum(waiting,width+1).astype(np.int32);ticks=np.cumsum(steps,axis=-1,dtype=np.int64)
        keep=(ticks<=width)&(offset[None,None,:]+count[:,:,None]<bound)
        ni,ki,mi=np.nonzero(keep);destination=count[ni,ki]+mi
        times[ni,ki,destination]=edges[b]+ticks[ni,ki,mi]-1
        count+=keep.sum(axis=-1,dtype=np.int32)
    return times

def readout(events,start_tick=500):
    events=np.asarray(events);n,k,b=events.shape;first=events[:,:,-1];tick=first.min(1)
    timeout=tick==NO_EVENT;ties=(first==tick[:,None]).sum(1)>1;ties&=~timeout
    choice=np.argmin(first,axis=1).astype(np.int32);choice[timeout|ties]=-1
    latency=np.full(n,np.nan);gap=np.full(n,np.nan);signed=np.full(n,np.nan);rates=np.full((n,k),np.nan)
    valid=np.flatnonzero(choice>=0)
    if len(valid):
        t=tick[valid];counts=((events[valid]<=t[:,None,None])&(events[valid]>t[:,None,None]-WINDOW_TICKS)).sum(2)
        r=counts/(WINDOW_TICKS*DT_MS/1000);winner=r[np.arange(len(valid)),choice[valid]]
        other=np.max(np.where(np.arange(k)[None,:]==choice[valid,None],-np.inf,r),axis=1)
        signed[valid]=winner-other;gap[valid]=np.maximum(signed[valid],0);rates[valid]=r
        latency[valid]=(t-start_tick)*DT_MS/1000
    return dict(choice=choice,tie=ties,timeout=timeout,L_s=latency,gap_hz=gap,signed_gap_hz=signed,
        causal_counter_rates_hz=rates,decision_tick=tick,model='independent_Bernoulli_race_control',
        full_native_Wang=False,confidence_feature='rectified chosen-minus-largest-other50mscounter-rate; signed value retained')

def simulate(evidence,slots,q95,setting,template,*,chunk=32,return_events=False):
    e=np.asarray(evidence,float);slots=np.asarray(slots);u=np.asarray(template)
    if e.ndim!=3 or e.shape[1]!=30 or e.shape[2] not in (3,4) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Frozen nonnegative(N,30,K)raw evidence required')
    repeats=u.shape[0]
    if u.shape!=(repeats,20,30,e.shape[2],MAX_BOUND) or slots.shape!=(len(e),repeats) or slots.dtype.kind not in 'iu' or np.any((slots<0)|(slots>=20)):raise ValueError('Image/repeat/stream-slot alignment differs')
    if not np.isfinite(q95) or q95<=0:raise ValueError('One static positive visual-TRAIN scale required')
    arrays={n:[] for n in ('choice','tie','timeout','L_s','gap_hz','signed_gap_hz','causal_counter_rates_hz','decision_tick')};event_blocks=[]
    for start in range(0,len(e),chunk):
        raw=e[start:start+chunk];mapped=setting.contrast*raw+(1-setting.contrast)*raw.mean(2,keepdims=True)
        probability=(40*setting.gain/q95)*mapped*DT_MS/1000
        if np.any(probability>1):raise ValueError('Sensory rate exceeds Bernoulli domain; no clipping')
        probabilities=np.repeat(probability[:,None],repeats,axis=1).reshape(-1,30,e.shape[2])
        random=u[np.arange(repeats)[None,:],slots[start:start+len(raw)]].reshape(-1,30,e.shape[2],MAX_BOUND)
        events=event_ticks(probabilities,random,setting.bound,bin_edges());r=readout(events)
        for name in arrays:
            value=r[name];arrays[name].append(value.reshape(len(raw),repeats,*value.shape[1:]))
        if return_events:event_blocks.append(events.reshape(len(raw),repeats,e.shape[2],setting.bound))
    result={n:np.concatenate(v) for n,v in arrays.items()}
    result.update(model='independent_Bernoulli_race_control',full_native_Wang=False,rate_inputs_are_raw_evidence=True,
        dt_ms=DT_MS,input_window_ms=[50.,1050.],simulation_end_ms=3000.,background='none; zero extra sensory input gives no event',
        forced_final_choice=False,per_image_normalization=False,probabilities_are_Bernoulli_event_probabilities_not_classifier_outputs=True)
    if return_events:result['event_ticks']=np.concatenate(event_blocks)
    return result
