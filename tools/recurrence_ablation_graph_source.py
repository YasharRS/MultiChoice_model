"""Explicit all-E/all-I recurrent transmission switches, no other graph edit."""
from pathlib import Path


def derive(root):
    source=(Path(root)/'decision/nmda_conductance_graph.py').read_bytes()
    changes=[
        (b'def build_nmda_graph(',b'def build_recurrence_graph(',1),
        (b'    fit_nmda_conductance : 1 (constant)',
         b'    fit_nmda_conductance : 1 (constant)\n    fit_recurrent_E : 1 (constant)\n    fit_recurrent_I : 1 (constant)',1),
        (b'gen = fit_nmda_conductance*nme*',b'gen = fit_recurrent_E*fit_nmda_conductance*nme*',1),
        (b'gen = fit_nmda_conductance*nmi*',b'gen = fit_recurrent_E*fit_nmda_conductance*nmi*',1),
        (b'    E.fit_nmda_conductance = I.fit_nmda_conductance = 1.',
         b'    E.fit_nmda_conductance = I.fit_nmda_conductance = 1.\n    E.fit_recurrent_E = I.fit_recurrent_E = 1.\n    E.fit_recurrent_I = I.fit_recurrent_I = 1.',1),
        (b'gea += ae*((1-selective)',b'gea += fit_recurrent_E*ae*((1-selective)',1),
        (b'gea += ai*arrivals_e_total',b'gea += fit_recurrent_E*ai*arrivals_e_total',1),
        (b'gi += gie*fit_inhibition*arrivals_i',b'gi += fit_recurrent_I*gie*fit_inhibition*arrivals_i',1),
        (b'gi += gii*fit_inhibition*arrivals_i',b'gi += fit_recurrent_I*gii*fit_inhibition*arrivals_i',1),
        (b'"*fit_inhibition_post",',b'"*fit_inhibition_post*fit_recurrent_I_post",',1)]
    for old,new,count in changes:
        if source.count(old)!=count:raise ValueError('Retained graph changed: '+repr(old))
        source=source.replace(old,new)
    return source


def materialize(root):
    root=Path(root);path=root/'decision/recurrence_ablation_graph.py';data=derive(root)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Never overwrite a changed ablation graph')
    else:path.write_bytes(data)
    return path
