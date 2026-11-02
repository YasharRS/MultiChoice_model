"""Prospective K4 fold-head policy with the unchanged empirical observer."""
from .human_native_comparison import training_rows,native_rows,calibrate_train

CONTEXTS=tuple(g+'_'+str(i) for g in ('source','subject') for i in range(5))


def context_native(reference,heads,name):
    if name not in CONTEXTS or set(heads)!=set(CONTEXTS):
        raise ValueError('All ten independently qualified K4 contexts required')
    return heads[name]
