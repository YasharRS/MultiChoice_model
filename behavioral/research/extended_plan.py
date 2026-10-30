"""Six-dimensional intrinsic search; source identities/CRNs match the first bank."""
from __future__ import annotations
import numpy as np
from behavioral.pilot.common import fingerprint
from .intrinsic_plan import make_search_plan as core_plan,PARAMETER_ORDER as CORE_ORDER,BOUNDS as CORE_BOUNDS
from decision.extended import ExtendedCircuit

VARIANT='extended_runtime_v2'
PARAMETER_ORDER=CORE_ORDER+('selective_recurrence_scale','excitatory_tau_ms')
BOUNDS=np.vstack((CORE_BOUNDS,[[.35,1.15],[10.,40.]]))


def make_search_plan(data,task,candidates,input_setting,sources_per_class=10):
    # Reuse only outcome-independent identity, control and padding construction.
    # Explicitly replace core circuits so added parameters cannot be discarded.
    result=core_plan(data,task,candidates,input_setting,sources_per_class)
    parameters={c['id']:ExtendedCircuit.from_dict(c['circuit']).to_dict() for c in candidates}
    for batch in result['batches']:batch['setting']['circuit']=parameters[batch['setting']['id']]
    result['circuit_variant']=VARIANT
    result.pop('plan_sha256');result['plan_sha256']=fingerprint(result)
    return result
