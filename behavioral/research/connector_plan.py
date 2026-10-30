"""Outcome-independent plans that vary robust sensory and actual Wang parameters."""
from __future__ import annotations
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.pilot.protocol import contrast
from behavioral.research.intrinsic_plan import make_search_plan
from decision.extended import ExtendedCircuit


def make_plan(capsule,task,candidates,sources_per_class=10):
    if not candidates or len({c['id'] for c in candidates})!=len(candidates):raise ValueError('Distinct sensory/circuit candidates required')
    batches=[];source_plan=None
    for candidate in candidates:
        name=candidate['evidence_case']
        if name not in capsule.cases or candidate['gain']<=0 or candidate['window_ms'] not in (250,500,1000,1500):raise ValueError('Invalid explicit sensory setting')
        if candidate['contrast'] not in (1.,1.5,2.,3.):raise ValueError('Unregistered sensory contrast')
        parameters=ExtendedCircuit.from_dict(candidate['circuit'])
        setting={key:candidate[key] for key in ('gain','contrast','window_ms','evidence_case')}
        partial=make_search_plan(dict(samples=capsule.samples),task,[candidate],setting,sources_per_class)
        source_plan=partial
        scheduled=[item for batch in partial['batches'] for item in batch['items'] if item is not None and 'control' not in item]
        # This bank simulates the noisy human stimuli. Unscheduled clean
        # diagnostics cannot invalidate its input range; any later clean/full
        # plan must validate the rows it actually sends to the same generator.
        e=contrast(np.stack([capsule.evidence(name,item) for item in scheduled]),candidate['contrast'])
        if e.max()*capsule.gain_hz(name,candidate['gain'])*.0001>1:raise ValueError('Scheduled sensory rate exceeds the actual Poisson source domain')
        for batch in partial['batches']:
            batch['index']=len(batches);batch['setting']['circuit']=parameters.to_dict();batch['setting']['mapping_sha256']=capsule.cases[name]['mapping_sha256']
            batches.append(batch)
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage='robust_connector_search',seed=1729,batch_size=20,batches=batches,
        candidates=candidates,sources=source_plan['sources'],sources_per_class=sources_per_class,human_outcomes_included=False,independent_final_test=False,
        sensory_kind='prepared_evidence_capsule',selection_scope='noisy visual TRAIN selects mappings; internal human CV selects behavioral/circuit parameters',
        native_random_policy=source_plan['native_random_policy'])
    result['plan_sha256']=fingerprint(result);return result
