"""Six intrinsic parameters; independent task fits, unchanged sensory interfaces."""
import numpy as np
from decision.synaptic_precision import SynapticCircuit

ORDER=('tau_nmda_ms','nmda_conductance_scale','excitatory_tau_ms',
       'inhibitory_tau_ms','background_scale','gaba_decay_ms')
BOUNDS=np.array([[80.,120.],[.85,1.15],[16.,24.],[8.,12.],[.975,1.025],[4.,6.]])
REFERENCE=np.array([100.,1.,20.,10.,1.,5.])


def circuit(unit):
    u=np.asarray(unit,float)
    if u.shape!=(6,) or not np.isfinite(u).all() or np.any((u<0)|(u>1)):
        raise ValueError('Exactly six finite bounded intrinsic coordinates required')
    values=BOUNDS[:,0]+u*(BOUNDS[:,1]-BOUNDS[:,0])
    return SynapticCircuit(**dict(zip(ORDER,values)))


def coordinates(parameters):
    p=parameters if isinstance(parameters,SynapticCircuit) else SynapticCircuit.from_dict(parameters)
    if (p.w_plus,p.inhibition_scale,p.selective_recurrence_scale,p.ampa_decay_ms,p.sensory_event_scale)!=(1.6,1.,1.,2.,1.):
        raise ValueError('Only the declared six intrinsic variables are free')
    u=(np.array([getattr(p,k) for k in ORDER])-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])
    if np.any((u<0)|(u>1)):raise ValueError('Outside the registered local intrinsic domain')
    return u


def key(task,context,unit):
    import hashlib,json
    if task not in ('3class','4class') or context!='source_0':raise ValueError('Initial original source0 context required')
    return hashlib.sha256(json.dumps(dict(task=task,context=context,parameters=circuit(unit).to_dict()),
        sort_keys=True,separators=(',',':')).encode()).hexdigest()


def joint_corner_points():
    return [dict(id='K'+task[0]+'_joint_'+name,task=task,
        changed={k:float(v) for k,v in zip(ORDER,BOUNDS[:,edge])})
        for task in ('3class','4class') for name,edge in [('low',0),('high',1)]]
