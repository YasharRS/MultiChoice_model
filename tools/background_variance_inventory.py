"""Explicit new physics members; frozen visual evidence/private IO unchanged."""
from pathlib import Path
from behavioral.pilot.common import read,sha
from tools.drive_time_native_inventory import PrivateSourceInventory

ADDITIONS=('behavioral/research/human_bridge_gpu.py','behavioral/research/wang_bo_plan.py',
    'decision/background_variance.py','decision/background_variance_validation.py',
    'behavioral/research/background_variance_plan.py','behavioral/research/background_variance_gpu.py',
    'behavioral/research/background_variance_runtime.py','bridge/background_variance_capsule.py')
ROOT=Path(__file__).resolve().parents[1]
CPU=ROOT.parent/'work/pooled_human_fit_20261103_v29/background_variance_CPU_validation_01'


def fixture_members():
    value=read(CPU/'report.json')
    if not value['passed']:raise ValueError('Complete new CPU proof required')
    result={'validation_evidence/background_variance/report.json':CPU/'report.json'}
    for case in value['cases'].values():
        for spec in case['files'].values():
            p=CPU/spec['path']
            if sha(p)!=spec['sha256']:raise ValueError('Frozen CPU fixture changed')
            result['validation_evidence/background_variance/'+spec['path']]=p
    return result


def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    ref=Path(job['reference_R10_jobs'])
    if sha(ref)!=job['reference_R10_jobs_sha256']:raise ValueError('Frozen reference jobs changed')
    old=next(j for j in read(ref)['jobs'] if j['tasks']==job['tasks'] and j['native_plan']['coverage']['shard_index']==0)
    result=sensory_reconstruction(old,capsule)
    return dict(status='verified',original_visual_evidence=result,human_supervision_used=False,
        frozen_mapping_unchanged=True,source_rates_and_jumps_changed=True,
        input_mean_preserved=True,image_normalization=False,new_SNN_extraction=False)
