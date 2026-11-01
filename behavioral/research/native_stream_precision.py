"""Descriptive precision of a fixed full-image native R10 bank.

Resample shared (seed, replica-slot) streams together across images and shards.
Retain the fixed stimulus set, with one total unit of weight per image. These
are conditional native-sampling intervals, not human or calibration intervals.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.special import rel_entr


class NativeStreamDesign:
    def __init__(self,rows,k):
        self.k=k;self.rows=rows
        self.images=sorted({int(r['index']) for r in rows})
        if len(rows)!=10*len(self.images):raise ValueError('Exactly ten actual paths per image required')
        keys=[(int(r['index']),int(r['repeat'])) for r in rows]
        if len(set(keys))!=len(keys) or set(keys)!={(i,r) for i in self.images for r in range(10)}:
            raise ValueError('Incomplete or duplicated native repeats')
        ordered=sorted(rows,key=lambda r:(int(r['index']),int(r['repeat'])))
        streams=[(int(r['physical_native_path']['seed']),int(r['physical_native_path']['slot'])) for r in ordered]
        self.streams=sorted(set(streams));stream_index={v:i for i,v in enumerate(self.streams)}
        self.stream=np.array([stream_index[s] for s in streams]).reshape(-1,10)
        if any(len(set(row))!=10 for row in self.stream):raise ValueError('Same image repeats reused a random stream')
        conditions=[];sources=[]
        for i in self.images:
            group=[r for r in ordered if r['index']==i]
            identity={(r['source_id'],float(r['noise_level']),int(r['label'])) for r in group}
            if len(identity)!=1:raise ValueError('A repeat changed stimulus identity')
            source,noise,label=identity.pop()
            if noise<=0 or not 0<=label<k:raise ValueError('Only presented noisy stimuli permitted')
            conditions.append((noise,label));sources.append(source)
        self.conditions=sorted(set(conditions));condition_index={v:i for i,v in enumerate(self.conditions)}
        self.condition=np.array([condition_index[v] for v in conditions])
        if len(self.conditions)!=5*k:raise ValueError('All five noise levels and classes required')
        if len(set(zip(sources,conditions)))!=len(self.images):raise ValueError('Duplicated source/noise stimulus')
        by_source=Counter(sources)
        if any(v!=5 for v in by_source.values()):raise ValueError('Each source needs all five noise levels')
        self.source=sources
        self.response=np.array([int(r['choice']) if r['choice']>=0 else k if r['tie'] else k+1 for r in ordered]).reshape(-1,10)
        self.unique=self.response<k
        self.latency=np.array([float(r['L_s']) if r['choice']>=0 else 0. for r in ordered]).reshape(-1,10)
        self.gap=np.array([float(r['gap_hz']) if r['choice']>=0 else 0. for r in ordered]).reshape(-1,10)
        if (np.any((self.response<0)|(self.response>=k+2)) or not np.isfinite(self.latency).all()
                or not np.isfinite(self.gap).all() or np.any(self.latency<0) or np.any(self.gap<0)):
            raise ValueError('Invalid native response/latency/gap')

    def image_weights(self,stream_counts=None,repeats=10):
        if repeats not in (1,3,5,10):raise ValueError('Prespecified descriptive repeat depths only')
        w=np.ones((len(self.images),repeats)) if stream_counts is None else np.asarray(stream_counts,float)[self.stream[:,:repeats]]
        if not np.isfinite(w).all() or np.any(w<0) or np.any(w.sum(axis=1)<=0):
            raise ValueError('Stream sample dropped an entire fixed image')
        return w/w.sum(axis=1,keepdims=True)

    def aggregate(self,stream_counts=None,repeats=10):
        w=self.image_weights(stream_counts,repeats);g=np.broadcast_to(self.condition[:,None],w.shape).ravel()
        response=self.response[:,:repeats].ravel();cols=self.k+2
        matrix=np.bincount(g*cols+response,weights=w.ravel(),minlength=len(self.conditions)*cols).reshape(-1,cols)
        matrix/=matrix.sum(axis=1,keepdims=True)
        unique=self.unique[:,:repeats];mass=np.bincount(g,weights=(w*unique).ravel(),minlength=len(self.conditions))
        result=dict(matrix=matrix,unique_fraction=matrix[:,:self.k].sum(axis=1))
        for name,values in (('L_s',self.latency),('gap_hz',self.gap)):
            total=np.bincount(g,weights=(w*values[:,:repeats]).ravel(),minlength=len(self.conditions))
            result[name]=np.divide(total,mass,out=np.full_like(total,np.nan),where=mass>0)
        return result


def choice_metrics(matrix,human,conditions):
    if matrix.shape!=human.shape or matrix.shape[0]!=len(conditions):raise ValueError('Human/native conditions differ')
    m=.5*(matrix+human);labels=np.array([g[1] for g in conditions]);ids=np.arange(len(labels))
    return dict(choice_jsd=float(np.mean(.5*(rel_entr(matrix,m)+rel_entr(human,m)).sum(axis=1))/np.log(2)),
        accuracy_mae=float(np.mean(abs(matrix[ids,labels]-human[ids,labels]))),
        model_accuracy=float(np.mean(matrix[ids,labels])),human_accuracy=float(np.mean(human[ids,labels])))


def precision(rows,k,*,human_matrix=None,iterations=200,seed=0):
    if type(iterations) is not int or iterations<2:raise ValueError('At least two bootstrap draws required')
    design=NativeStreamDesign(rows,k);point=design.aggregate();rng=np.random.default_rng(seed)
    samples={name:[] for name in point};metric_samples=[];rejected=0
    while len(samples['matrix'])<iterations:
        counts=np.bincount(rng.integers(len(design.streams),size=len(design.streams)),minlength=len(design.streams))
        try:values=design.aggregate(counts)
        except ValueError:
            rejected+=1
            if rejected>100:raise ValueError('Too many stream draws dropped a fixed image')
            continue
        for name,value in values.items():samples[name].append(value)
        if human_matrix is not None:metric_samples.append(choice_metrics(values['matrix'],human_matrix,design.conditions))
    def interval(sample):
        array=np.asarray(sample);finite=np.isfinite(array).all(axis=0)
        # A missing decision is not a zero latency. An incomplete CI stays null.
        lower=np.full(array.shape[1:],np.nan);upper=lower.copy()
        if finite.any():lower[finite],upper[finite]=np.quantile(array[:,finite],[.025,.975],axis=0)
        return dict(lower=lower.tolist(),upper=upper.tolist(),all_draws_defined=finite.tolist())
    intervals={name:interval(sample) for name,sample in samples.items()}
    def collapse(value):
        labels=np.array([g[1] for g in design.conditions]);ids=np.arange(len(labels))
        return dict(accuracy=value['matrix'][ids,labels].reshape(5,k).mean(axis=1),
            unique_fraction=value['unique_fraction'].reshape(5,k).mean(axis=1),
            L_s=value['L_s'].reshape(5,k).mean(axis=1),gap_hz=value['gap_hz'].reshape(5,k).mean(axis=1))
    collapsed_samples=[collapse({name:values[i] for name,values in samples.items()}) for i in range(iterations)]
    collapsed=dict(noise_levels=sorted({g[0] for g in design.conditions}),
        point={n:v.tolist() for n,v in collapse(point).items()},
        intervals={n:interval([s[n] for s in collapsed_samples]) for n in collapsed_samples[0]})
    if human_matrix is not None:
        labels=np.array([g[1] for g in design.conditions]);ids=np.arange(len(labels))
        collapsed['fixed_human_accuracy']=human_matrix[ids,labels].reshape(5,k).mean(axis=1).tolist()
    convergence=[]
    for n in (1,3,5,10):
        value=design.aggregate(repeats=n);record=dict(repeats=n,native_paths=n*len(design.images),
            matrix=value['matrix'].tolist(),unique_fraction=value['unique_fraction'].tolist(),
            max_condition_probability_difference_from_R10=float(abs(value['matrix']-point['matrix']).max()))
        if human_matrix is not None:record['descriptive_fixed_human_metrics']=choice_metrics(value['matrix'],human_matrix,design.conditions)
        convergence.append(record)
    result=dict(schema='fixed_stimulus_shared_stream_precision_v1',conditions=[list(g) for g in design.conditions],
        native_paths=len(rows),images=len(design.images),actual_stream_clusters=[list(s) for s in design.streams],
        independent_stream_clusters=len(design.streams),bootstrap_draws=iterations,rejected_empty_image_draws=rejected,
        point={n:v.tolist() for n,v in point.items()},intervals=intervals,noise_summary=collapsed,nested_repeat_diagnostics=convergence,
        resampling='Shared(seed,replica-slot) count multiplies every matching path across all images/shards; normalize within fixed image before pooling. No image or human resampling.',
        interpretation='Conditional native-sampling uncertainty from the observed stream clusters; not12600independent neural samples, new independent seeds, human uncertainty, or observation-calibration uncertainty.',
        new_fits=0,new_native_paths=0,model_selection_performed=False,goal_complete=False)
    if metric_samples:
        result['fixed_human_metric_intervals']={name:dict(point=choice_metrics(point['matrix'],human_matrix,design.conditions)[name],
            lower=float(np.quantile([m[name] for m in metric_samples],.025)),upper=float(np.quantile([m[name] for m in metric_samples],.975)))
            for name in metric_samples[0]}
    def clean(value):
        if isinstance(value,dict):return {n:clean(v) for n,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    return clean(result)
