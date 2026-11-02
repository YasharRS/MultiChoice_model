"""Explicit frozen human-TRAIN transport and fixed-parameter precision scope."""
from copy import deepcopy
from behavioral.pilot.common import read,sha
from tools.drive_time_native_inventory import ADDITIONS as OLD_ADDITIONS,PrivateSourceInventory,verify_evidence as retained_evidence_proof
from behavioral.research.drive_matched_native_plan import verify_training_gain
from tools.drive_matched_patch_artifact import source_patch_job

ADDITIONS=OLD_ADDITIONS+('behavioral/research/drive_matched_native_plan.py',
                         'behavioral/research/native_precision_plan.py','behavioral/research/native_precision_gpu.py')

def transported_cases(design):
    ref=design['connector_TRAIN_review']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('Original independently reviewed head bank changed')
    review=read(ref['path'])
    if review['status']!='verified' or not review['all80_last_iterates_checked']:raise ValueError('Complete numerical TRAIN review required')
    result={}
    for task,family in design['family_by_task'].items():
        names=sorted(r['context']+'__'+r['family'] for r in review['records'] if r['task']==task and r['family']==family and r['native_probe_eligible'])
        if len(names)!=design['transported_contexts'][task] or len(names)!=len(set(names)):raise ValueError('Frozen transported head scope differs')
        result[task]=names
    return result

def executed_cases(design):
    transported=transported_cases(design);result={t:['source_'+str(i)+'__'+family for i in range(5)] for t,family in design['family_by_task'].items()}
    if any(not set(v)<=set(transported[t]) for t,v in result.items()):raise ValueError('An unqualified numerical head entered precision study')
    return result

def verify_evidence(job,capsule):
    design=job['human_bridge_design'];task=job['tasks'][0];transported=transported_cases(design);executed=executed_cases(design)
    if set(capsule.human_contexts)!=set(transported[task]) or job['native_plan']['coverage']['contexts']!=executed[task]:
        raise ValueError('Transported and actually executed contexts must remain distinct and exact')
    view=deepcopy(job);view['human_bridge_design']=dict(design,TRAIN_review=design['connector_TRAIN_review'],eligible_cases=transported)
    proof=retained_evidence_proof(view,capsule);plan=job['native_plan']
    for name,gain in plan['calibrated_gain_by_context'].items():
        if plan['gain_rule']=='mean_matched':verify_training_gain(capsule,name,plan['reference_candidate'],gain)
        elif task!='3class' or gain!=16.:raise ValueError('Original physical gain changed')
        c=next(c for c in plan['candidates'] if c['evidence_case']==name)
        if c['mapping_sha256']!=capsule.cases[name]['mapping_sha256']:raise ValueError('Head weights changed')
    proof.update(transported_contexts=transported[task],executed_source_contexts=executed[task],
        frozen_human_heads_unchanged=True,q95_replaced=False,image_normalization=False,
        gain_rule=plan['gain_rule'],no_new_parameter_point=True,reference_repeat_extension=plan['reference_repeat'])
    return proof
