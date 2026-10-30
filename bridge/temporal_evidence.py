"""Causal bin-specific Ridge projections fitted on source-grouped visual TRAIN."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from .augmented_evidence import drive
from .evidence import encoded,ALPHAS
from .data import sha256

MEAN_LOSS_LAMBDAS=(.01,.03,.1,.3,1.)


def image_design(times,n):
    if times.shape[0]!=n*30:raise ValueError('Thirty ordered sparse rows per image required')
    c=times.tocoo();f=times.shape[1]
    return csr_matrix((c.data,(c.row//30,c.col+(c.row%30)*f)),shape=(n,30*f))


@dataclass
class TemporalEvidenceModel:
    classes:tuple
    representation:str
    weights:np.ndarray
    rms:np.ndarray
    positive_scale95:float
    fit_manifest:dict
    alpha:float
    family:str='linear_temporal'
    temporal:bool=True

    def transform(self,array,chunk=32):
        x=encoded(array,self.representation);out=[]
        for start in range(0,len(x),chunk):
            raw=np.einsum('ntf,tkf->ntk',x[start:start+chunk].astype(float)/self.rms,self.weights,optimize=True)
            out.append(drive(raw,self.fit_manifest['drive_mode']))
        return np.concatenate(out)

    def sparse_transform(self,data,indices):
        indices=np.asarray(indices,dtype=int);raw=np.empty((len(indices),30,len(self.classes)))
        for t in range(30):raw[:,t]=data['matrices']['times'][indices*30+t].dot((self.weights[t]/self.rms[t]).T)
        return drive(raw,self.fit_manifest['drive_mode'])

    @property
    def parameters(self):return int(self.weights.size)

    def set_mode(self,mode,data,clean_indices):
        # Fixed TRAIN-derived calibration changes with the declared drive mode;
        # no per-image normalization and no validation values enter this scale.
        self.fit_manifest=dict(self.fit_manifest,drive_mode=mode)
        e=self.sparse_transform(data,clean_indices)
        if not np.isfinite(e).all() or not all(np.any(e[:,:,c]>0) for c in range(len(self.classes))):raise ValueError('No finite clean TRAIN evidence for a class')
        self.positive_scale95=float(np.quantile(e[e>0],.95));return self

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Temporal mappings are immutable')
        np.savez_compressed(path,weights=self.weights,rms=self.rms)
        metadata=dict(schema='causal_temporal_spike_mapping_v1',classes=list(self.classes),representation=self.representation,family=self.family,temporal=True,
            positive_scale95=self.positive_scale95,fit_manifest=self.fit_manifest,alpha=self.alpha,npz_sha256=sha256(path),parameters=self.parameters,
            zero_input_output='zero',bias=False,required_loader='bridge.temporal_evidence.TemporalEvidenceModel')
        path.with_suffix('.json').write_text(json.dumps(metadata,indent=2,allow_nan=False));return metadata

    @classmethod
    def load(cls,path):
        path=Path(path);m=json.loads(path.with_suffix('.json').read_text())
        if m['schema']!='causal_temporal_spike_mapping_v1' or sha256(path)!=m['npz_sha256']:raise ValueError('Temporal mapping schema/hash differs')
        with np.load(path,allow_pickle=False) as a:w=a['weights'].copy();rms=a['rms'].copy()
        f=3600 if m['representation']=='regional_sum' else 400;k=len(m['classes'])
        if w.shape!=(30,k,f) or rms.shape!=(30,f) or not np.isfinite(w).all() or not np.isfinite(rms).all() or np.any(rms<=0) or not np.isfinite(m['positive_scale95']) or m['positive_scale95']<=0:
            raise ValueError('Malformed temporal mapping arrays')
        return cls(tuple(m['classes']),m['representation'],w,rms,m['positive_scale95'],m['fit_manifest'],m['alpha'])


def fit_temporal(data,design,indices,alpha,*,mean_loss_lambda=None):
    indices=np.asarray(indices,dtype=int);rows=[data['rows'][i] for i in indices];classes=tuple(data['classes']);k=len(classes);f=data['matrices']['times'].shape[1]
    if mean_loss_lambda is None:
        if alpha not in ALPHAS:raise ValueError('Registered sum-loss alpha required')
    else:
        if alpha is not None or mean_loss_lambda not in MEAN_LOSS_LAMBDAS:raise ValueError('Explicit registered mean-loss lambda requires alpha=None')
        alpha=float(mean_loss_lambda)*len(indices)
    if design.shape!=(len(data['rows']),30*f):raise ValueError('Aligned spatiotemporal TRAIN design required')
    if any(r['split']!='train_augmented' for r in rows):raise ValueError('Only visual TRAIN may fit temporal evidence')
    labels=np.array([r['label'] for r in rows])
    if any(not np.any(labels==c) for c in range(k)):raise ValueError('Every TRAIN class is required')
    x=design[indices].astype(float);rms=np.sqrt(np.asarray(x.power(2).mean(axis=0)).ravel());rms[rms==0]=1.
    x=x.multiply(1/rms).tocsr();weights=[];fits=[]
    for c in range(k):
        result=lsqr(x,np.where(labels==c,1.,-1/(k-1)),damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=2000)
        record=dict(class_index=c,istop=int(result[1]),iterations=int(result[2]),residual=float(result[3]));fits.append(record)
        if result[1] not in (1,2):raise RuntimeError('Temporal Ridge did not converge: '+json.dumps(record))
        weights.append(result[0])
    w=np.asarray(weights).reshape(k,30,f).transpose(1,0,2);clean=indices[[r['noise_level']==0 for r in rows]]
    if not len(clean):raise ValueError('Clean TRAIN is required for physical input scaling')
    manifest=dict(training_data='clean_and_noisy_visual_TRAIN_only',source_ids=sorted({r['source_id'] for r in rows}),row_count=len(rows),
        provenance=data['provenance'],linear_fits=fits,drive_mode='instant',input_scaling='TRAIN-only per-bin RMS; no centering or intercept',
        temporal_interpretation='learned signed bin contributions; future input never contributes to earlier evidence',
        percentile_scale='positive clean training-fold evidence only')
    if mean_loss_lambda is not None:manifest['regularization']=dict(convention='mean squared error plus lambda L2',lambda_value=float(mean_loss_lambda),effective_sum_loss_alpha=alpha,training_rows=len(indices))
    model=TemporalEvidenceModel(classes,data['provenance']['representation'],w,rms.reshape(30,f),1.,manifest,alpha)
    return model.set_mode('instant',data,clean)
