"""TRAIN-derived class gains and a fixed causal time envelope for spike evidence.

These operations do not normalize individual images or noise conditions.
They change the connector, not the frozen SNN or recurrent Wang circuit.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .augmented_evidence import drive
from .data import sha256

BETAS=(0.,.5,1.)
POWERS=(0.,1.,2.)


def raw_sparse(weights,rms,temporal,data,indices):
    indices=np.asarray(indices,dtype=int);k=weights.shape[1] if temporal else weights.shape[0]
    raw=np.empty((len(indices),30,k),dtype=np.float64)
    scaled=weights/rms[:,None,:] if temporal else weights/rms
    for t in range(30):raw[:,t]=data['matrices']['times'][indices*30+t].dot(scaled[t].T if temporal else scaled.T)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite signed spike evidence')
    return raw


def row_weights(rows,k):
    if not rows or any(r['split']!='train_augmented' or r['label'] not in range(k) for r in rows):
        raise ValueError('Only visual TRAIN rows may determine class normalization')
    counts={}
    for r in rows:
        key=r['label'],float(r['noise_level']);counts[key]=counts.get(key,0)+1
    if {c for c,_ in counts}!=set(range(k)):raise ValueError('All TRAIN classes required')
    return np.array([1/(len(counts)*counts[r['label'],float(r['noise_level'])]) for r in rows])


def class_scales(evidence,rows,beta):
    e=np.asarray(evidence,dtype=np.float64)
    if e.ndim!=3 or e.shape[:2]!=(len(rows),30) or not np.isfinite(e).all() or np.any(e<0) or beta not in BETAS:
        raise ValueError('Finite nonnegative ordered TRAIN evidence and registered beta required')
    weights=row_weights(rows,e.shape[2]);rms=np.sqrt(np.einsum('n,ntk->k',weights,e*e)/30.)
    if beta==0:return np.ones(e.shape[2]),rms
    if np.any(rms<=0):raise ValueError('A class has zero TRAIN evidence; normalization cannot invent activity')
    gains=np.exp(beta*(np.log(rms).mean()-np.log(rms)))
    if not np.isfinite(gains).all() or np.any((gains<.1)|(gains>10.)):
        raise ValueError('Explicit class-gain domain exceeded; no hidden clipping')
    return gains,rms


def calibrate(raw,mode,gains,power):
    raw=np.asarray(raw,dtype=np.float64);gains=np.asarray(gains,dtype=np.float64)
    if (raw.ndim!=3 or raw.shape[1]!=30 or gains.shape!=(raw.shape[2],) or
            not np.isfinite(gains).all() or np.any(gains<=0) or power not in POWERS):
        raise ValueError('Thirty ordered bins, finite positive fixed class gains and registered time power required')
    envelope=np.power(np.arange(1,31,dtype=float)/30.,power)
    result=drive(raw,mode)*gains[None,None,:]*envelope[None,:,None]
    if not np.isfinite(result).all():raise ValueError('Nonfinite calibrated evidence; no hidden clipping')
    return result


def clean_scale(evidence,rows):
    evidence=np.asarray(evidence)
    if evidence.ndim!=3 or evidence.shape[:2]!=(len(rows),30) or not np.isfinite(evidence).all() or np.any(evidence<0):raise ValueError('Invalid calibrated TRAIN evidence')
    clean=np.array([r['noise_level']==0 for r in rows]);e=evidence[clean]
    if not clean.any() or any(r['split']!='train_augmented' for r in rows):raise ValueError('Clean visual TRAIN required for rate scaling')
    positive=e[e>0]
    if not len(positive):raise ValueError('No positive clean TRAIN evidence')
    return float(np.quantile(positive,.95))


@dataclass
class CausalCalibratedEvidenceModel:
    classes:tuple
    representation:str
    temporal:bool
    weights:np.ndarray
    rms:np.ndarray
    gains:np.ndarray
    positive_scale95:float
    fit_manifest:dict
    alpha:float
    family:str='causal_calibrated_linear'

    @property
    def parameters(self):return int(self.weights.size+self.gains.size)

    def sparse_transform(self,data,indices):
        return calibrate(raw_sparse(self.weights,self.rms,self.temporal,data,indices),
            self.fit_manifest['drive_mode'],self.gains,self.fit_manifest['time_power'])

    def transform(self,array,chunk=64):
        from .evidence import encoded
        x=encoded(array,self.representation);parts=[]
        for start in range(0,len(x),chunk):
            a=x[start:start+chunk].astype(float)/self.rms
            raw=np.einsum('ntf,tkf->ntk',a,self.weights,optimize=True) if self.temporal else np.einsum('ntf,kf->ntk',a,self.weights,optimize=True)
            parts.append(calibrate(raw,self.fit_manifest['drive_mode'],self.gains,self.fit_manifest['time_power']))
        return np.concatenate(parts)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Calibrated mapping snapshots are immutable')
        np.savez_compressed(path,weights=self.weights,rms=self.rms,gains=self.gains)
        metadata=dict(schema='causal_calibrated_spike_mapping_v1',classes=list(self.classes),representation=self.representation,
            temporal=self.temporal,family=self.family,alpha=self.alpha,positive_scale95=self.positive_scale95,fit_manifest=self.fit_manifest,
            parameters=self.parameters,npz_sha256=sha256(path),bias=False,zero_input_output='zero',
            input_interpretation='spike-derived evidence, not probabilities or newly emitted SNN spikes',required_loader='bridge.causal_calibration.CausalCalibratedEvidenceModel')
        path.with_suffix('.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n',encoding='utf-8');return metadata

    @classmethod
    def load(cls,path):
        path=Path(path);m=json.loads(path.with_suffix('.json').read_text())
        if m['schema']!='causal_calibrated_spike_mapping_v1' or sha256(path)!=m['npz_sha256']:raise ValueError('Calibrated mapping hash/schema differs')
        with np.load(path,allow_pickle=False) as a:w=a['weights'].copy();r=a['rms'].copy();g=a['gains'].copy()
        k=len(m['classes']);f=3600 if m['representation']=='regional_sum' else 400
        if (w.shape!=((30,k,f) if m['temporal'] else (k,f)) or r.shape!=((30,f) if m['temporal'] else (f,))
                or g.shape!=(k,) or not all(np.isfinite(a).all() for a in (w,r,g)) or np.any(r<=0) or np.any(g<=0)
                or not np.isfinite(m['positive_scale95']) or m['positive_scale95']<=0
                or m['fit_manifest']['time_power'] not in POWERS or m['fit_manifest']['class_rms_beta'] not in BETAS):
            raise ValueError('Malformed calibrated mapping arrays')
        return cls(tuple(m['classes']),m['representation'],m['temporal'],w,r,g,m['positive_scale95'],m['fit_manifest'],m['alpha'])
