"""Outcome-independent image/slot plans for actual Wang circuit optimization."""
from __future__ import annotations
import hashlib,math
import numpy as np
from behavioral.pilot.common import fingerprint,NOISES
from decision.tunable import CircuitParameters

PARAMETER_ORDER=('w_plus','inhibition_scale','tau_nmda_ms','background_scale')
BOUNDS=np.array([[1.4,1.9],[.75,1.25],[75.,150.],[.85,1.15]],dtype=float)


def sobol_candidates():
    from scipy.stats import qmc
    points=qmc.Sobol(4,scramble=True,seed=0).random_base2(3)
    values=BOUNDS[:,0]+points*(BOUNDS[:,1]-BOUNDS[:,0])
    return [dict(id=f'sobol-{i:02d}',circuit=CircuitParameters(**dict(zip(PARAMETER_ORDER,row))).to_dict(),unit_point=point.tolist(),proposal='fixed_Sobol_seed0')
            for i,(row,point) in enumerate(zip(values,points))]


def search_sources(data,k,n=10):
    rows=data['samples']['test_noisy'];labels={row['source_id']:row['label'] for row in rows}
    result=[]
    for label in range(k):
        values=[s for s,c in labels.items() if c==label]
        values.sort(key=lambda s:hashlib.sha256(('0|intrinsic-search|'+s).encode()).hexdigest())
        if len(values)<n:raise ValueError('Insufficient independent source images')
        result.extend(dict(source_id=s,label=label) for s in values[:n])
    return result


def make_search_plan(data,task,candidates,input_setting,sources_per_class=10):
    k=int(task[0]);sources=search_sources(data,k,sources_per_class)
    lookup={(r['source_id'],r['noise_level']):i for i,r in enumerate(data['samples']['test_noisy'])}
    if len(candidates)!=len({c['id'] for c in candidates}) or not candidates:raise ValueError('Distinct circuit candidates required')
    batches=[]
    def add(items,setting,phase):
        batches.append(dict(index=len(batches),items=items+[None]*(20-len(items)),setting=setting,phase=phase))
    for candidate in candidates:
        parameters=CircuitParameters.from_dict(candidate['circuit'])
        setting=dict(input_setting,id=candidate['id'],circuit=parameters.to_dict())
        # Twenty independent background controls support the <=1/20 crossing gate.
        add([dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)],setting,'background_control')
        controls=[]
        for slot in range(20):
            target=slot%(k+1)-1
            controls.append(dict(control='equal' if target<0 else 'preferred',preferred=target,source_id=f'control/{target}',label=-1,noise_level=0.,repeat=slot//(k+1)))
        add(controls,setting,'rotating_control')
        for noise in NOISES:
            items=[dict(source_id=s['source_id'],label=s['label'],split='test_noisy',index=lookup[s['source_id'],noise],
                        noise_level=noise,repeat=0,role='pooled_intrinsic_search') for s in sources]
            for start in range(0,len(items),20):add(items[start:start+20],setting,'intrinsic_search')
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage='intrinsic_search',seed=1729,batch_size=20,batches=batches,
        candidates=candidates,sources=sources,sources_per_class=sources_per_class,human_outcomes_included=False,independent_final_test=False,
        native_random_policy='independent replicas; same source-slot placement and native seed across competing circuit parameters')
    result['plan_sha256']=fingerprint(result);return result


def control_evidence(item,k,gain_hz):
    """Known constant sensory rates, expressed in the connector's physical scale."""
    kind=item['control']
    if kind=='background':rates=np.zeros(k)
    elif kind=='equal':rates=np.full(k,40.)
    elif kind=='preferred':
        rates=np.full(k,40.*(1.-.256/(k-1)));rates[item['preferred']]=40.*(1.+.256)
    else:raise ValueError('Unknown circuit control')
    return np.broadcast_to(rates/gain_hz,(30,k)).copy()
