"""Source-grouped noisy-TRAIN evidence mappings with explicit causal drive modes.

The SNN remains frozen. Integrated signed drive is a connector memory, not a
claim that cumulative flags represent repeated original spikes. No probabilities
or behavioral observations enter these mappings.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.sparse.linalg import lsqr
from .evidence import encoded,ALPHAS
from .data import sha256

MODES=('instant','signed_integrated')


def drive(scores,mode):
    if mode not in MODES:raise ValueError('Unknown causal evidence drive mode')
    scores=np.asarray(scores,dtype=np.float64)
    if scores.ndim!=3 or not np.isfinite(scores).all():raise ValueError('Finite (N,T,K) signed scores required')
    return np.maximum(scores if mode=='instant' else np.cumsum(scores,axis=1),0.)


@dataclass
class RobustEvidenceModel:
    classes:tuple
    family:str
    representation:str
    weights:np.ndarray
    rms:np.ndarray
    positive_scale95:float
    fit_manifest:dict
    alpha:float|None
    temporal:bool=False

    @property
    def parameters(self):return int(self.weights.size)

    def gain_hz(self,multiplier):return 40.*float(multiplier)/self.positive_scale95

    def transform(self,array,chunk=96):
        x=encoded(array,self.representation);parts=[]
        for start in range(0,len(x),chunk):
            raw=np.einsum('ntf,kf->ntk',x[start:start+chunk].astype(np.float64)/self.rms,self.weights,optimize=True)
            parts.append(drive(raw,self.fit_manifest['drive_mode']))
        return np.concatenate(parts)

    def sparse_transform(self,data,indices):
        indices=np.asarray(indices,dtype=int);rows=(indices[:,None]*30+np.arange(30)).ravel()
        raw=np.asarray(data['matrices']['times'][rows].dot((self.weights/self.rms).T)).reshape(len(indices),30,len(self.classes))
        return drive(raw,self.fit_manifest['drive_mode'])

    def set_mode(self,mode,data,clean):
        clean=np.asarray(clean,dtype=int)
        if mode not in MODES or not len(clean) or any(data['rows'][i]['noise_level']!=0 or data['rows'][i]['split']!='train_augmented' for i in clean):raise ValueError('Causal mode scaling requires clean visual TRAIN only')
        self.fit_manifest=dict(self.fit_manifest,drive_mode=mode)
        evidence=self.sparse_transform(data,clean)
        if not np.isfinite(evidence).all() or not all(np.any(evidence[:,:,c]>0) for c in range(len(self.classes))):raise ValueError('A class has no positive clean TRAIN evidence')
        self.positive_scale95=float(np.quantile(evidence[evidence>0],.95));return self

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Robust mapping snapshots are immutable')
        np.savez_compressed(path,weights=self.weights,rms=self.rms)
        meta=dict(schema='robust_spike_evidence_mapping_v1',classes=list(self.classes),family=self.family,representation=self.representation,
            temporal=False,positive_scale95=self.positive_scale95,fit_manifest=self.fit_manifest,alpha=self.alpha,npz_sha256=sha256(path),
            parameters=self.parameters,zero_input_output='zero',bias=False,required_loader='bridge.augmented_evidence.RobustEvidenceModel')
        p=path.with_suffix('.json');temporary=p.with_suffix('.json.tmp');temporary.write_text(json.dumps(meta,indent=2,allow_nan=False));temporary.replace(p)
        return meta

    @classmethod
    def load(cls,path):
        path=Path(path);meta=json.loads(path.with_suffix('.json').read_text())
        if meta['schema']!='robust_spike_evidence_mapping_v1' or sha256(path)!=meta['npz_sha256']:raise ValueError('Robust mapping schema/hash differs')
        with np.load(path,allow_pickle=False) as a:w=a['weights'].copy();rms=a['rms'].copy()
        model=cls(tuple(meta['classes']),meta['family'],meta['representation'],w,rms,meta['positive_scale95'],meta['fit_manifest'],meta['alpha'])
        f=3600 if model.representation=='regional_sum' else 400
        if w.shape!=(len(model.classes),f) or rms.shape!=(f,) or not np.isfinite(w).all() or not np.isfinite(rms).all() or np.any(rms<=0) or not np.isfinite(model.positive_scale95) or model.positive_scale95<=0 or model.fit_manifest['drive_mode'] not in MODES:
            raise ValueError('Invalid robust model arrays/settings')
        return model


def fit_augmented(data,indices,*,family,mode,alpha=None,mean_loss_lambda=None):
    if family not in ('linear','soft') or mode not in MODES:raise ValueError('Unsupported robust evidence family/mode')
    indices=np.asarray(indices,dtype=int);rows=[data['rows'][i] for i in indices];labels=np.array([r['label'] for r in rows]);classes=tuple(data['classes']);k=len(classes)
    if any(not np.any(labels==c) for c in range(k)):raise ValueError('Every class must have training observations')
    if any(r['split']!='train_augmented' for r in rows):raise ValueError('Only audited augmented visual TRAIN is allowed')
    x=data['matrices']['totals'][indices].astype(np.float64);f=x.shape[1]
    manifest=dict(training_data='clean_and_noisy_visual_TRAIN_only',source_ids=sorted({r['source_id'] for r in rows}),row_count=len(rows),
        source_count=len({r['source_id'] for r in rows}),drive_mode=mode,provenance=data['provenance'],temporal=False,
        input_scaling='TRAIN-only RMS without centering',percentile_scale='positive clean TRAIN evidence only',bias=False)
    if family=='linear':
        if mean_loss_lambda is None:
            if alpha not in ALPHAS:raise ValueError('Unregistered Ridge alpha')
        else:
            from .temporal_evidence import MEAN_LOSS_LAMBDAS
            if alpha is not None or mean_loss_lambda not in MEAN_LOSS_LAMBDAS:raise ValueError('Explicit registered mean-loss lambda requires alpha=None')
            alpha=float(mean_loss_lambda)*len(indices)
            manifest['regularization']=dict(convention='mean squared error plus lambda L2',lambda_value=float(mean_loss_lambda),effective_sum_loss_alpha=alpha,training_rows=len(indices))
        rms=np.sqrt(np.asarray(x.power(2).mean(axis=0)).ravel());rms[rms==0]=1.;design=x.multiply(1/rms).tocsr();weights=[];fits=[]
        for c in range(k):
            solved=lsqr(design,np.where(labels==c,1.,-1./(k-1)),damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=2000)
            result=dict(class_index=c,istop=int(solved[1]),iterations=int(solved[2]),residual=float(solved[3]))
            if result['istop'] not in (1,2):raise RuntimeError('Robust Ridge did not converge: '+json.dumps(result))
            weights.append(solved[0]);fits.append(result)
        weights=np.asarray(weights);manifest['linear_fits']=fits
    else:
        if mean_loss_lambda is not None:raise ValueError('Soft pooling has no Ridge regularization')
        means=np.vstack([np.asarray(x[labels==c].mean(axis=0)).ravel() for c in range(k)])
        weights=np.maximum(means-(means.sum(axis=0,keepdims=True)-means)/(k-1),0.);denom=weights.sum(axis=1,keepdims=True)
        weights=np.divide(weights,denom,out=np.zeros_like(weights),where=denom>0);rms=np.ones(f);alpha=None
        manifest['input_scaling']='none; class-wise normalized soft feature weights'
    model=RobustEvidenceModel(classes,family,data['provenance']['representation'],weights,rms,1.,manifest,alpha)
    clean=indices[[r['noise_level']==0 for r in rows]]
    if not len(clean):raise ValueError('Clean TRAIN is required for a task-wide percentile scale')
    evidence=model.sparse_transform(data,clean)
    if not all(np.any(evidence[:,:,c]>0) for c in range(k)) or not np.isfinite(evidence).all():raise ValueError('A class has no positive clean TRAIN evidence')
    model.positive_scale95=float(np.quantile(evidence[evidence>0],.95));return model
