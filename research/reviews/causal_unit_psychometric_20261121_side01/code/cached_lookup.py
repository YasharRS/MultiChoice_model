"""Exact lookup acceleration: cache only immutable candidate first-event bins.

No loss formula, candidate, summation order, move, seed or stopping rule changes.
The normal path remains in use for selected removals and shortlisted swaps.
"""
import numpy as np


class CachedCandidateLookup:
    def __init__(self,first,eligible,cells,original):
        self.first=first;self.eligible=eligible;self.original=original
        self.indices=cells['indices']
        self.bins=[[first[np.ix_(images,ids)] for images in self.indices] for ids in eligible]
        self.bytes=sum(b.nbytes for option in self.bins for b in option)

    def __call__(self,first,ids,lookup,state,cells,chunk=8192):
        option=next((i for i,ref in enumerate(self.eligible) if ids is ref),None)
        if first is not self.first or option is None or cells['indices'] is not self.indices:
            return self.original(first,ids,lookup,state,cells,chunk=chunk)
        losses=np.empty(len(ids))
        for left in range(0,len(ids),chunk):
            width=min(chunk,len(ids)-left);errors=np.empty((len(self.indices),width))
            for group,images in enumerate(self.indices):
                bins=self.bins[option][group][:,left:left+width]
                changes=lookup[images[:,None],bins].mean(axis=0)
                errors[group]=state['means'][group]+changes-cells['target'][group]
            values=np.square(errors).mean(axis=0);values[~np.isfinite(values)]=np.inf
            losses[left:left+width]=values
        return losses
