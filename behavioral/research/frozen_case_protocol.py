"""Lightweight, outcome-independent copy of the registered physical settings.

The submitted notebook builder is preserved. Tests require byte-equivalent
setting dictionaries, while CPU analysis needs no notebook authoring packages.
"""
from decision.extended import ExtendedCircuit


def candidates():
    settings=[('baseline',8.,1000.,1.6,1.),('gain',16.,1000.,1.6,1.),
              ('duration',8.,500.,1.6,1.),('recurrence',8.,1000.,1.4,1.),
              ('inhibition',8.,1000.,1.6,1.2)]
    return [dict(id='case-'+name,evidence_case='causal-kernel',gain=gain,
                 contrast=1.,window_ms=window,
                 circuit=ExtendedCircuit(w_plus=wp,inhibition_scale=inh).to_dict(),
                 proposal='Prespecified matched SNN-case input/circuit control; no human or TEST outcome selection')
            for name,gain,window,wp,inh in settings]
