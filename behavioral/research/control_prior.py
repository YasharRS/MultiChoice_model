"""Deduplicated nominal neural controls, separate from human-fit observations."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from behavioral.pilot.common import read,sha,fingerprint
from decision.extended import ExtendedCircuit
from .extended_plan import PARAMETER_ORDER
from .gated_readout import GATE_FRACTIONS
from behavioral.pilot.common import THRESHOLDS


def protocol():
    root=Path(__file__).resolve().parents[2]
    return dict(seed=1729,mean_hz=40.,coherence=.256,background_n=20,gate_fractions=GATE_FRACTIONS,
        thresholds_hz=THRESHOLDS,causal_window_ms=50.,pool_size=240,
        control_rule_sha256=sha(root/'behavioral/research/control_eligibility.py'),
        readout_sha256=sha(root/'behavioral/research/gated_readout.py'))


def identity(record):
    circuit=ExtendedCircuit.from_dict(record['circuit'])
    return fingerprint(dict(task=record['task'],parameters=[float(getattr(circuit,k)) for k in PARAMETER_ORDER],
        window_ms=float(record['window_ms']),seed=record['seed'],slot_protocol=record['slot_protocol']))


def deduplicate(records):
    groups=defaultdict(list)
    for record in records:groups[identity(record)].append(record)
    result=[]
    for key,rows in sorted(groups.items()):
        labels={r['controls_eligible'] for r in rows};base=rows[0]
        result.append(dict(identity_sha256=key,task=base['task'],circuit=base['circuit'],window_ms=base['window_ms'],seed=base['seed'],
            controls_eligible=next(iter(labels)) if len(labels)==1 else None,
            status='consistent' if len(labels)==1 else 'discordant_excluded',
            physical_source_count=len(rows),distinct_activity_signatures=len({r['activity_signature'] for r in rows}),
            sources=rows,duplicate_runs_counted_as_independent_controls=False))
    return result


def load(path,task):
    from decision.extended_validation import source_hashes
    value=read(path)
    if value['schema']!='wang_nominal_control_prior_v1' or value['status']!='verified' or value['model_source_hashes']!=source_hashes():
        raise ValueError('Current exact full-Wang control-prior provenance required')
    if value['protocol_sha256']!=fingerprint(protocol()):raise ValueError('Nominal control eligibility protocol changed')
    for name,digest in value['inputs'].items():
        if sha(name)!=digest:raise ValueError('A nominal-control source payload changed: '+name)
    return [r for r in value['records'] if r['task']==task and r['status']=='consistent']
