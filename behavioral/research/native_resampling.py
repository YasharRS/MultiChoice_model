"""Conditional resampling of real native paths and paired stimulus sources.

A seed/replica-slot stream is reused across images, so it is a crossed cluster,
not a new independent random draw for every row. No observation quadrature or
readout view is ever counted as a neural repetition. Source sampling preserves
class balance and can additionally retain the fixed internal source folds.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np


def stratified_counts(items,strata,rng):
    items=sorted(items)
    if not items or len(items)!=len(set(items)) or set(items)!=set(strata):
        raise ValueError('A complete, nonduplicated fixed stratum map is required')
    groups=defaultdict(list)
    for item in items:groups[strata[item]].append(item)
    counts={item:0 for item in items}
    for key in sorted(groups,key=str):
        values=groups[key]
        sampled=rng.multinomial(len(values),np.full(len(values),1/len(values)))
        counts.update(zip(values,map(int,sampled)))
    return counts


def checked_counts(counts,keys):
    if set(counts)!=set(keys) or any(isinstance(v,(bool,np.bool_)) or
            not isinstance(v,(int,np.integer)) or v<0 for v in counts.values()):
        raise ValueError('Nonnegative integer multiplicities of all declared clusters required')


class NativeResamplingLayout:
    def __init__(self,rows,k):
        if not rows:raise ValueError('Real repeated native paths are required')
        self.rows=rows;self.k=k;self.images=defaultdict(list);self.source_labels={}
        self.row_streams=[];physical=set();seen=defaultdict(set);repeats=defaultdict(set)
        first=rows[0]
        for index,row in enumerate(rows):
            if row['phase'] not in ('full_repeated_evaluation','subset_repeated_evaluation') or row['noise_level']<=0:
                raise ValueError('Only explicit noisy native repetitions are resampled here')
            if any(row[key]!=first[key] for key in ('candidate','setting','threshold_hz','readout_gate_fraction')):
                raise ValueError('Readout views or different model settings cannot become repetitions')
            source=row['source_id'];label=row['label'];image=source,float(row['noise_level'])
            if not 0<=label<k or source in self.source_labels and self.source_labels[source]!=label:
                raise ValueError('Fixed source class identity differs')
            self.source_labels[source]=label
            path=row['physical_native_path'];stream=path['seed'],path['slot']
            identity=path['ref'],path['version'],path['batch'],path['slot'],path['seed']
            if (path['version']!=1 or path['seed']==1729 or path['seed']!=row['native_seed']
                    or path['slot']!=row['slot'] or path['batch']!=row['batch']
                    or not 0<=path['slot']<20 or row['expected_slot']!=row['slot']
                    or identity in physical or stream in seen[image] or row['repeat'] in repeats[image]):
                raise ValueError('A physical path, stream or readout view was reused as a repetition')
            self.images[image].append(index);seen[image].add(stream);repeats[image].add(row['repeat'])
            physical.add(identity);self.row_streams.append(stream)
        counts={len(indices) for indices in self.images.values()}
        if len(counts)!=1 or not 10<=next(iter(counts))<=20:
            raise ValueError('At least10 real native paths per stimulus required')
        self.repetitions=next(iter(counts))
        if any(values!=set(range(self.repetitions)) for values in repeats.values()):
            raise ValueError('Native repetition identities are incomplete')
        if set(self.source_labels.values())!=set(range(k)):
            raise ValueError('Every class must remain in the source strata')
        levels={noise for _,noise in self.images}
        if len(levels)!=5 or any({n for s,n in self.images if s==source}!=levels for source in self.source_labels):
            raise ValueError('All five noisy variants of every source must remain together')
        self.streams=sorted(set(self.row_streams))
        self.image_streams={image:{self.row_streams[i] for i in ids} for image,ids in self.images.items()}

    def source_counts(self,rng,source_folds=None):
        if source_folds is not None and set(source_folds)!=set(self.source_labels):
            raise ValueError('The fixed source-fold population differs')
        strata={source:(label,source_folds[source]) if source_folds is not None else label
                for source,label in self.source_labels.items()}
        return stratified_counts(self.source_labels,strata,rng)

    def stream_counts(self,rng):
        """Retain all images; redraw an empty-image sample without using outcomes."""
        for redraws in range(1000):
            counts=dict(zip(self.streams,map(int,rng.multinomial(len(self.streams),
                np.full(len(self.streams),1/len(self.streams))))))
            if all(sum(counts[s] for s in streams)>0 for streams in self.image_streams.values()):
                return counts,redraws
        raise RuntimeError('Could not sample native clusters without removing an image')

    def weights(self,source_counts,stream_counts):
        checked_counts(source_counts,self.source_labels);checked_counts(stream_counts,self.streams)
        for label in range(self.k):
            ids=[s for s,c in self.source_labels.items() if c==label]
            if sum(source_counts[s] for s in ids)!=len(ids):
                raise ValueError('Source resampling must retain each class population size')
        if sum(stream_counts.values())!=len(self.streams):
            raise ValueError('Native cluster population size changed')
        weights=np.zeros(len(self.rows),dtype=float)
        for image,indices in self.images.items():
            values=np.asarray([stream_counts[self.row_streams[i]] for i in indices],dtype=float)
            if values.sum()<=0:raise ValueError('A native resample removed an entire image')
            # Normalize within an image, rather than accidentally giving an
            # image extra mass when more of its slots were sampled.
            weights[indices]=source_counts[image[0]]*len(indices)*values/values.sum()
        return weights

    def weighted_rows(self,weights):
        weights=np.asarray(weights,dtype=float)
        if weights.shape!=(len(self.rows),) or not np.isfinite(weights).all() or np.any(weights<0):
            raise ValueError('Finite nonnegative path weights required')
        if np.all(weights==1):return [dict(row) for row in self.rows]
        return [dict(row,_resample_weight=float(w)) for row,w in zip(self.rows,weights)]

    def paired_with(self,other):
        return self.k==other.k and self.source_labels==other.source_labels and self.image_streams==other.image_streams
