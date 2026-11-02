"""Retained source/weight proofs plus explicit global-gain control semantics.

The old private-input/output distinction and frozen-head reconstruction are
reused. This adapter does not relabel human supervision as visual-only data.
"""
from copy import deepcopy
from behavioral.pilot.common import read,sha
from tools.drive_time_native_inventory import (
    ADDITIONS as OLD_ADDITIONS, PrivateSourceInventory, verify_evidence as retained_evidence_proof,
)
from behavioral.research.drive_matched_native_plan import verify_training_gain
from tools.drive_matched_patch_artifact import source_patch_job

ADDITIONS=OLD_ADDITIONS+('behavioral/research/drive_matched_native_plan.py',
                         'behavioral/research/drive_matched_native_gpu.py')


def selected_cases(registration):
    ref=registration['connector_TRAIN_review']
    if sha(ref['path'])!=ref['sha256']:
        raise ValueError('Independently reviewed connector bank changed')
    review=read(ref['path'])
    if review['status']!='verified' or not review['all80_last_iterates_checked']:
        raise ValueError('All original numerical head attempts must remain reviewed')
    result={}
    for task,family in registration['objective_family_by_task'].items():
        names=sorted(r['context']+'__'+r['family'] for r in review['records']
                     if r['task']==task and r['family']==family and r['native_probe_eligible'])
        if len(names)!=registration['expected_contexts'][task] or len(names)!=len(set(names)):
            raise ValueError('Registered frozen family/head coverage differs')
        result[task]=names
    return result


def verify_evidence(job,capsule):
    reg=job['human_bridge_design'];expected=selected_cases(reg);task=job['tasks'][0]
    if set(capsule.human_contexts)!=set(expected[task]):
        raise ValueError('A different frozen connector entered the gain control')
    # Explicit schema adapter for the original mathematical head proof only.
    # Actual remote job/registration equality is checked by the new collector.
    view=deepcopy(job)
    view['human_bridge_design']=dict(reg,TRAIN_review=reg['connector_TRAIN_review'],eligible_cases=expected)
    proof=retained_evidence_proof(view,capsule)
    plan=job['native_plan']
    for name,gain in plan['calibrated_gain_by_context'].items():
        verify_training_gain(capsule,name,plan['reference_candidate'],gain)
        chosen=next(c for c in plan['candidates'] if c['evidence_case']==name)
        if chosen['mapping_sha256']!=capsule.cases[name]['mapping_sha256']:
            raise ValueError('The head weights changed instead of only its input gain')
    proof.update(global_gain_recomputed_from_ownTRAIN=True,only_registered_sensory_gain_changed=True,
                 frozen_human_heads_unchanged=True,q95_replaced=False,image_normalization=False)
    return proof
