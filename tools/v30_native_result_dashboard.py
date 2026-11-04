"""Read-only display of the independently sealed current pilot, never success."""
from pathlib import Path
import json
import hashlib


def reviewed(root):
    try:
        p=Path(root)/'research/NATIVE_IMAGE_RESULT_REVIEW_20261104_v30.json'
        value=json.loads(p.read_text(encoding='utf-8-sig'))
        if value['schema']!='sealed_six_account_actual_native_pilot_review_v30' or value['goal_complete'] or value['human_fit_accepted']:
            return None
        for name in ('choices','choice_review','matched_observer_review','independent_noise_only_control','costs'):
            spec=value[name];path=Path(spec['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:return None
        execution=json.loads(Path(value['execution']['path']).read_text(encoding='utf-8-sig'))
        spec=execution['jobs_manifest'];path=Path(spec['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:return None
        manifest=json.loads(path.read_text(encoding='utf-8-sig'))
        value['_refs']={j['kernel_slug'] for j in manifest['jobs']};return value
    except (OSError,ValueError,KeyError,TypeError):return None


def applies(proof,job):return proof is not None and job.get('kernel_slug') in proof['_refs']


def stage_label(proof):
    return f"Goal30: {proof['new_actual_image_paths']} native paths / {proof['published_files']} files reviewed; K3 partial choice gain, confidence worse; K4 no qualified point; human fit not accepted"


def job_line(proof,job):
    if job.get('current_recurrence_image_v30'):
        return 'Reviewed: background quiet; minimal40Hz preferred control failed; descriptive choices only; no Wang-necessity claim'
    if job['job']=='wang-prec2p5-3c':
        return 'Reviewed: five choice guards pass; JSD error lower; confidence error worse; pilot only, no final fit or promotion'
    return 'Reviewed: original separate choice guards failed; no reporter rescue or best promotion'


def local_rows(proof):
    value=proof['comparisons'][0];a,b=value['candidate'],value['reference']
    k3=dict(task='3class',stage='Goal30 actual precision R3 / matched ownTRAIN reports',status='reviewed_partial_gain_not_accepted',
        phase=f"a2.5 J {b['components']['total']:.3f}->{a['components']['total']:.3f}; confidence MAE {b['raw']['C_mean_mae']:.2f}->{a['raw']['C_mean_mae']:.2f}; choice endpoints still fail margins",
        fit_complete=True,independent_review_verified=True,full_human_fit_acceptance_met=False)
    k4=dict(task='4class',stage='Goal30 actual precision R3 / original choice guards',status='reviewed_no_qualified_point',
        phase='a1.5/a2.5 failed separate choice guards; no new time/confidence fit; current R10 reference preserved',
        fit_complete=True,independent_review_verified=True,full_human_fit_acceptance_met=False)
    return [k3,k4]
