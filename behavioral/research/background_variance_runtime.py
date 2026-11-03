"""Audit actual standalone jump AND rate arrays, not requested parameters."""
import numpy as np


def snapshot(network,arguments,parameters):
    import brian2 as br
    cfg=network.config;eta=parameters.background_jump_scale;result={}
    if parameters.background_scale!=1. or eta not in (1.,1.5,2.):
        raise ValueError('Registered physical noise factor required')
    for label,n,jump in [('background_e',cfg.n_e,2.1/25),('background_i',cfg.n_i,1.62/20)]:
        source=network.objects[label];syn=network.objects[label+'_connection']
        for suffix,view,unit in [('hz',source.rates,br.Hz),('jump',syn.w,1)]:
            matches=[v for key,v in arguments.items() if getattr(key,'variable',None) is view.variable]
            if len(matches)!=1:raise ValueError('Exactly one executable rate/jump argument per native source required')
            actual=np.asarray(matches[0]/unit)
            if suffix=='hz':
                base=np.where(np.arange(n)<cfg.n_choices*240,2392.,2400.) if label=='background_e' else np.full(n,2400.)
                expected=np.tile(base,cfg.batch_size)/eta
            else:expected=np.full(cfg.batch_size*n,jump*eta)
            if (actual.dtype!=np.float64 or actual.shape!=expected.shape
                    or not np.array_equal(actual,expected) or not np.isfinite(actual).all()):
                raise ValueError('Actual native background jump/rate differs from registered mean-preserving input')
            result[label+'_'+suffix]=actual.copy()
    return result
