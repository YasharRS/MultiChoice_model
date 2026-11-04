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


def kinetic_stage(entries):
    """A new nominal block supersedes closed gain/CPU-only status labels."""
    try:
        newest=max(entries,key=lambda e:e.get('stamp',''))
        path=Path(newest['state_path']).parent/'verified_nominal_01.json'
        if path.exists():
            proof=read(path)
            if proof['status']=='verified':
                eligible=sum(c['nominal_control_eligible'] for j in proof['jobs'] for c in j['cases'])
                return f'Goal30: four kinetic controls independently verified; {eligible}/4 nominal-qualified. Exact-head image pilot/behavioral scoring pending; human fit not accepted.'
    except (OSError,ValueError,KeyError,TypeError):pass
    return 'Goal30: K3 E-tau24/NMDA120 and K4 I-tau12/GABA6 nominal GPU controls; full2000 neurons, two devices/account. Actual CUDA gates/default replay/controls pending; no new human fit.'


def kinetic_image_stage(entries):
    try:
        newest=max(entries,key=lambda e:e.get('stamp',''));work=Path(newest['state_path']).parent;path=work/'verified_images_01/comparison.json'
        if path.exists():
            result=read(path)
            if result['status']=='verified':
                review_path=work/'ownTRAIN_choice_review_01.json'
                if review_path.exists():
                    review=read(review_path)
                    if review['status']=='verified' and bound(review['native_bank'])==result and not review['eligible_for_matched_observers']:
                        root=Path(__file__).resolve().parents[1]
                        closed=root/'research/PROTECTED_TEMPORAL_READOUT_RESULT_20261104_v30.json'
                        if closed.exists():
                            stage=read(closed)
                            checked=bound(stage['independent_readout_review'])
                            if checked['status']=='verified_TRAIN_sensitivity_not_model_selection':
                                return 'Goal30: protected N120 and four causal readout probes closed negative; best retained. Full540/720 human-stimulus alignment verified; six-parameter classical native fit is preparation only, not running. Human fit unaccepted.'
                        return 'Goal30: exact K3 head9506 / NMDA120 closed negative:405 actual paths verified; choice loss4.13%worse, bias increased. Protected best retained; temporal-transfer bottleneck audit, no accepted human fit.'
                return 'Goal30: exact K3 head9506 / NMDA120 native405-path bank verified. Original ownTRAIN choice guards and matched behavioral scoring pending; no accepted human fit.'
    except (OSError,ValueError,KeyError,TypeError):pass
    return 'Goal30: exact K3 head9506 / NMDA120 vs cached100;135 TRAIN images x3 actual paths,34 batches,two GPUs. Frozen SNN/input/readout; native measurement and independent review pending. Other3 kinetic points failed nominal controls.'
