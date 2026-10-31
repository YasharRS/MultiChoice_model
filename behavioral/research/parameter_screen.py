"""Paired three-path screening of intrinsic parameters in the full Wang graph.

This is deliberately a lower-fidelity *search* experiment. It cannot satisfy
the ten-path, full-image confirmation contract. Each image moves through three
different native replica slots; observation views are never extra repetitions.
"""
from __future__ import annotations
from copy import deepcopy
from collections import Counter, defaultdict
import numpy as np
from behavioral.pilot.common import fingerprint
from .connector_plan import make_plan as single_path_plan
from .extended_plan import PARAMETER_ORDER, BOUNDS
from decision.extended import ExtendedCircuit

STAGE = 'robust_intrinsic_screen_r3'


def memory_pair(task, case='reference-global-temporal'):
    """A predeclared one-coordinate contrast, not a claimed fitted optimum."""
    if task not in ('3class', '4class'):
        raise ValueError('An explicit three- or four-choice task is required')
    common = dict(evidence_case=case, gain=8., contrast=1., window_ms=1000.)
    alternate = ExtendedCircuit(tau_nmda_ms=75. if task == '3class' else 150.)
    return [dict(id='paired-original', circuit=ExtendedCircuit().to_dict(), **common),
            dict(id='nmda-fast' if task == '3class' else 'nmda-slow',
                 circuit=alternate.to_dict(), **common)]


def qualified_pair(task, case, setting):
    """Carry an actual control-qualified circuit into a fixed-input comparison.

    File provenance and technical qualification are checked by the builder.
    This function prevents a nominee from also changing the sensory mapping,
    gain, contrast or duration while claiming an intrinsic circuit effect.
    """
    common = dict(evidence_case=case, gain=8., contrast=1., window_ms=1000.)
    if task not in ('3class', '4class') or any(setting.get(key) != value for key, value in common.items()):
        raise ValueError('Qualified intrinsic screen must retain the exact reference sensory input')
    circuit = ExtendedCircuit.from_dict(setting['circuit'])
    if circuit == ExtendedCircuit():
        raise ValueError('Control nominee must change a real intrinsic parameter')
    values = np.array([getattr(circuit, key) for key in PARAMETER_ORDER])
    if not np.isfinite(values).all() or np.any(values < BOUNDS[:, 0]) or np.any(values > BOUNDS[:, 1]):
        raise ValueError('Qualified circuit outside the registered intrinsic search domain')
    return [dict(id='paired-original', circuit=ExtendedCircuit().to_dict(), **common),
            dict(id='qualified-' + setting['id'], circuit=circuit.to_dict(), **common)]


def make_plan(capsule, task, candidates, sources_per_class=10):
    if len(candidates) != 2:
        raise ValueError('Exactly two paired circuits keep this screen within one notebook')
    if candidates[0]['id'] != 'paired-original' or ExtendedCircuit.from_dict(candidates[0]['circuit']) != ExtendedCircuit():
        raise ValueError('The first measured circuit must be the actual original Wang reference')
    sensory = ('evidence_case', 'gain', 'contrast', 'window_ms')
    if any(c.get(key) != candidates[0].get(key) for c in candidates for key in sensory):
        raise ValueError('Intrinsic comparison must hold connector and sensory input fixed')
    for c in candidates:
        p = ExtendedCircuit.from_dict(c['circuit'])
        values = np.array([getattr(p, key) for key in PARAMETER_ORDER])
        if np.any(values < BOUNDS[:, 0]) or np.any(values > BOUNDS[:, 1]):
            raise ValueError('Use the explicit six-parameter extended search domain')
    if ExtendedCircuit.from_dict(candidates[1]['circuit']) == ExtendedCircuit():
        raise ValueError('The alternative must change an actual intrinsic Wang parameter')
    base = single_path_plan(capsule, task, candidates, sources_per_class)
    batches = []
    for candidate in candidates:
        local = [b for b in base['batches'] if b['setting']['id'] == candidate['id']]
        controls = [b for b in local if b['phase'] in ('background_control', 'rotating_control')]
        data = [b for b in local if b['phase'] == 'intrinsic_search']
        if len(controls) != 2 or not data:
            raise ValueError('Both full twenty-path controls and image inputs are required')
        for b in controls:
            row = deepcopy(b); row['index'] = len(batches); batches.append(row)
        for repeat in range(3):
            for b in data:
                row = deepcopy(b); row['index'] = len(batches)
                row['phase'] = 'intrinsic_r3_search'; row['items'] = [None] * 20
                for base_slot, item in enumerate(b['items']):
                    if item is not None:
                        slot = (base_slot + repeat) % 20
                        row['items'][slot] = dict(item, repeat=repeat, expected_slot=slot,
                                                role='internal_three_path_intrinsic_search')
                batches.append(row)
    slots = defaultdict(set); multiplicity = Counter()
    for b in batches:
        for slot, item in enumerate(b['items']):
            if item is not None and 'control' not in item:
                key = b['setting']['id'], item['index']
                slots[key].add(slot); multiplicity[key] += 1
    if set(multiplicity.values()) != {3} or any(len(s) != 3 for s in slots.values()):
        raise ValueError('Every image requires exactly three distinct native paths per circuit')
    result = deepcopy(base)
    result.update(stage=STAGE, batches=batches,
        coverage=dict(scope='internal_intrinsic_R3_screen', full_evaluation=False,
                      native_repeats_per_image=3, sources_per_class=sources_per_class,
                      images_per_circuit=5*sources_per_class*int(task[0]),
                      native_image_paths_per_circuit=15*sources_per_class*int(task[0])),
        parameter_order=list(PARAMETER_ORDER), search_bounds=BOUNDS.tolist(),
        full_human_fit_acceptance_met=False,
        native_random_policy='Native seed1729; each image rotates through three distinct replica slots. Competing intrinsic circuits use identical image/seed/slot schedules. Shared streams across images are retained and must be clustered in uncertainty analyses.',
        selection_scope='Exploratory intrinsic search with all20 humans locally; full-image ten-path confirmation still mandatory.')
    result.pop('plan_sha256'); result['plan_sha256'] = fingerprint(result)
    return result
