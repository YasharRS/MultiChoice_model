"""Bound current closures; keep CPU implementation gates distinct from a fit."""
from pathlib import Path
import hashlib,json


def read(path):
    p=Path(path)
    if p.stat().st_size>2*1024**2:raise ValueError('Small dashboard indexes only')
    return json.loads(p.read_text(encoding='utf-8-sig'))


def bound(spec):
    p=Path(spec['path'])
    with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=spec['sha256']:raise ValueError('Display proof changed')
    return read(p)


def closure(root):
    try:
        value=read(Path(root)/'research/LOG_GAIN_CONFIRMATION_RESULT_20261104_v30.json')
        if (value['status']!='closed_negative_scientific_result_reference_retained'
                or value['goal_complete'] or value['human_fit_accepted'] or value['best_replaced']):return None
        bank=bound(value['native_bank']);proof=bound(value['independent_choice_review'])
        if bank['status']!='verified' or proof['status']!='verified' or proof['selected_by_ownTRAIN']!='reference':return None
        manifest=bound(bank['jobs_manifest']);value['_refs']={j['kernel_slug'] for j in manifest['jobs']}
        return value
    except (OSError,ValueError,KeyError,TypeError):return None


def local_rows(root):
    rows=[]
    try:
        proof=read(Path(root)/'research/SMOOTH_SPIKE_LINK_RESULT_20261104_v30.json')
        checked=bound(proof['independent_review'])
        if checked['status']=='verified' and not checked['CPU_proposal_gate_qualified']:
            rows.append(dict(task='4class',stage='Smooth spike-to-evidence link / original source0 TRAIN',status='reviewed_negative_no_GPU_promotion',
                phase='9 inner +1 final fits converged; choice JSD/accuracy-pattern error worse. No GPU job, reporter rescue or best replacement.',
                independent_review_verified=True,fit_complete=True,process_liveness_verified=False,full_context_coverage=False,
                full_human_fit_acceptance_met=False,new_native_paths=0))
    except (OSError,ValueError,KeyError,TypeError):pass
    try:
        state=read(Path(root)/'research/GOAL_EXECUTION_20261104_v30.json')
        proof=bound(state['current_protected_kinetic_preparation'])
        checked=bound(proof['independent_review'])
        if checked['status']=='verified_CPU_only_CUDA_and_native_images_pending':
            rows.append(dict(task='3class / 4class',stage='Exact protected heads / four new Wang kinetic values',status='CPU_verified_CUDA_and_native_images_pending',
                phase='8 mixed-slot full2000-neuron cases: defaults/dense/replica isolation/state sensitivity passed. K3E24/N120; K4I12/GABA6. No new human fit.',
                independent_review_verified=True,fit_complete=False,process_liveness_verified=False,full_context_coverage=False,
                full_human_fit_acceptance_met=False,new_native_paths=0))
    except (OSError,ValueError,KeyError,TypeError):pass
    return rows


def stage_label():
    return 'Goal30: gain confirmation rejected (bias/omissions); protected best retained. Exact-best kinetic CPU gates passed; CUDA/native fitting pending. Human fit not accepted.'
