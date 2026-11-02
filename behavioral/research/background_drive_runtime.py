"""Audit the actual standalone argument arrays, independently of vector builder."""
import numpy as np


def snapshot(network,arguments,parameters):
    import brian2 as br
    cfg=network.config;result={}
    for key,size in [('background_e',cfg.n_e),('background_i',cfg.n_i)]:
        view=network.objects[key].rates
        variable=view.variable
        matches=[v for k,v in arguments.items() if getattr(k,'variable',None) is variable]
        if len(matches)!=1:raise ValueError('Missing/duplicate actual background rate argument')
        actual=np.asarray(matches[0]/br.Hz)
        if key=='background_e':
            one=np.where(np.arange(size)<cfg.n_choices*240,2392.,2400.)
        else:one=np.full(size,2400.)
        expected=np.tile(one,cfg.batch_size)*parameters.background_scale
        if (actual.dtype!=np.float64 or actual.shape!=expected.shape or not np.isfinite(actual).all()
                or not np.array_equal(actual,expected) or np.max(actual)*cfg.dt_ms/1000>1):
            raise ValueError('Actual background rate vector differs from registered full-neuron coefficient')
        result[key+'_hz']=actual.copy()
    return result
