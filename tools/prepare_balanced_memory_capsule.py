"""Materialize a previously TRAIN-locked K3 mapping without any TEST selection.

Existing three candidate payloads remain byte-identical. The fourth case is a
new balanced temporal memory, computed from verified frozen spike caches.
This prepares schedules only: no SNN extraction/training or Wang simulation.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,copy,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.causal_calibration import CausalCalibratedEvidenceModel
from bridge.activation_data import load_activation_test
from bridge.evidence_capsule import EvidenceCapsule


def independent_transform(model,features):
    """Per-bin matrix multiply + explicit running memory, separate from einsum."""
    a=np.asarray(features).reshape(len(features),30,3600).astype(np.float64)
    running=np.zeros((len(a),len(model.classes)));out=np.empty((len(a),30,len(model.classes)))
    if not model.temporal or model.representation!='regional_sum' or model.fit_manifest['drive_mode']!='signed_integrated':
        raise ValueError('This new hypothesis is regional temporal signed memory')
    for t in range(30):
        running+=a[:,t]@(model.weights[t]/model.rms[t][None,:]).T
        out[:,t]=np.maximum(running,0)*model.gains*((t+1)/30)**model.fit_manifest['time_power']
    return out


def extend_lock(old,entry,report):
    lock=copy.deepcopy(old);name=report['nominee']['id']
    if name in lock['selection']['3class']:raise ValueError('The new hypothesis already exists')
    lock['selection']={'3class':lock['selection']['3class']}
    lock['selection']['3class'][name]=entry
    lock['balanced_memory_revision']=dict(selection_report_sha256=sha(report['selection_report_path']),test_used=False,human_used=False)
    return lock


def prepare(selection_path,parent,output):
    selection_path,parent,output=(Path(p).resolve() for p in (selection_path,parent,output))
    if output.exists():raise FileExistsError('Preserve each new frozen sensory capsule')
    started=time.monotonic();selected=read(selection_path);source=read(parent/'manifest.json');task='3class'
    if (selected['status']!='train_locked_not_gpu_evaluated' or selected['uses_test'] or selected['uses_human']
            or selected['snn_training'] or not selected['independent_normalization_verified']
            or not selected['original_ridge_weights_unchanged'] or not selected['rate_domain_valid']):
        raise ValueError('Independent TRAIN-only mapper must be locked before reading TEST')
    for field,path in (('source_sha256',selected['source_report']),('independent_review_sha256',selected['independent_review']),
        ('selection_sha256',selection_path.parent/'selection.json'),('model_sha256',selected['model'])):
        if sha(path)!=selected[field]:raise ValueError('Frozen TRAIN selection or mapper changed')
    old=EvidenceCapsule(parent,sha(parent/'manifest.json'),task,selected['checkpoint_sha256'])
    if source['tasks'][task]['parameter_sha256']!=selected['parameter_sha256']:raise ValueError('Frozen SNN parameters differ')
    model_path=Path(selected['model']);model=CausalCalibratedEvidenceModel.load(model_path)
    if sha(model_path.with_suffix('.json'))!=selected['metadata_sha256'] or tuple(old.classes)!=model.classes:
        raise ValueError('Task or calibrated metadata differs')
    base_name=selected['nominee']['base_case'];base_case=next(c for c in old.cases.values() if c.get('base_case')==base_name)
    if any(model.fit_manifest['provenance'][key]!=base_case[key] for key in ('threshold','profile','activation_settings')):
        raise ValueError('Mapping activation identity differs')
    name=selected['nominee']['id'];relative=task+'/'+name+'/mapping.npz'
    entry=dict(model_sha256=sha(model_path),metadata_sha256=sha(model_path.with_suffix('.json')),family=model.family,representation=model.representation,
        temporal=model.temporal,threshold=base_case['threshold'],mode='signed_integrated',class_rms_beta=model.fit_manifest['class_rms_beta'],time_power=model.fit_manifest['time_power'],
        model_path=str(model_path),base_case=base_name,positive_scale95=model.positive_scale95)
    selected=dict(selected,selection_report_path=str(selection_path));lock=extend_lock(old.locked_selection,entry,selected)
    output.mkdir(parents=True);write(output/'visual_train_selection.json',lock);locked_digest=sha(output/'visual_train_selection.json')
    # The lock is on disk before the first evaluation-feature reader is called.
    manifest=copy.deepcopy(source);manifest.update(status='preparing',tasks={task:copy.deepcopy(source['tasks'][task])},selection_sha256=locked_digest,
        parent_sensory_manifest=str(parent/'manifest.json'),parent_sensory_manifest_sha256=sha(parent/'manifest.json'),
        connector_revision='balanced_causal_memory_followup',new_mapper_selection=str(selection_path),new_mapper_selection_sha256=sha(selection_path))
    original_copies=[]
    for case in old.cases.values():
        files={case['mapping_relative_path']:case['mapping_sha256'],str(Path(case['mapping_relative_path']).with_suffix('.json')):case['mapping_metadata_sha256']}
        files.update({v['relative_path']:v['sha256'] for v in case['splits'].values()})
        for rel,digest in files.items():
            src=(parent/rel).resolve();dst=(output/rel).resolve()
            if not src.is_relative_to(parent) or not dst.is_relative_to(output) or sha(src)!=digest:raise ValueError('Source escaped or changed')
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
            if sha(dst)!=digest:raise ValueError('Preserved candidate changed')
            original_copies.append(dict(relative=rel,sha256=digest))
    dest=output/relative;dest.parent.mkdir(parents=True)
    shutil.copy2(model_path,dest);shutil.copy2(model_path.with_suffix('.json'),dest.with_suffix('.json'))
    new_case=dict(threshold=base_case['threshold'],profile=base_case['profile'],activation_settings=base_case['activation_settings'],family=model.family,
        temporal=True,representation='regional_sum',mapping_relative_path=relative,mapping_sha256=sha(dest),mapping_metadata_sha256=sha(dest.with_suffix('.json')),
        positive_scale95=model.positive_scale95,drive_mode='signed_integrated',class_rms_beta=model.fit_manifest['class_rms_beta'],time_power=model.fit_manifest['time_power'],
        alpha=model.alpha,training_scope='clean_and_noisy_visual_TRAIN_only',base_case=base_name,activation_test_proof_sha256=source['activation_test_proof_sha256'],
        training_binding=dict(report_path=str(selection_path),report_sha256=sha(selection_path),original_conditional_report=selected['source_report'],original_conditional_report_sha256=selected['source_sha256']),splits={})
    manifest['tasks'][task]['cases'][name]=new_case;write(output/'manifest.json',manifest)
    checks=[]
    if sha(source['activation_test_proof'])!=source['activation_test_proof_sha256']:raise ValueError('Activation TEST proof changed')
    for split in ('test_clean','test_noisy'):
        data=load_activation_test(source['activation_test_proof'],task,split,'regional_sum');features=data['arrays']['regional_sum'];rows=data['samples']
        if data['provenance']['checkpoint_sha256']!=selected['checkpoint_sha256'] or data['provenance']['parameter_sha256']!=selected['parameter_sha256']:
            raise ValueError('TEST data came from different frozen SNN')
        e=model.transform(features);independent=independent_transform(model,features)
        np.testing.assert_allclose(e,independent,atol=1e-11,rtol=1e-10)
        for key in ('profile','activation_settings','threshold'):
            if data['provenance'][key]!=model.fit_manifest['provenance'][key]:raise ValueError('TRAIN/TEST activation mismatch')
        expected=old.samples[split]
        if [(r['source_id'],r['label'],r['noise_level']) for r in rows]!=[(r['source_id'],r['label'],r['noise_level']) for r in expected]:raise ValueError('Source/label/noise row order changed')
        labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);ids=np.array([r['source_id'] for r in rows])
        # Labels are stored for alignment, but never enter the transformation.
        if model.positive_scale95!=selected['positive_scale95'] or sha(model_path)!=selected['model_sha256']:raise ValueError('TEST changed a TRAIN parameter')
        technical_max=float(e.max()*320/model.positive_scale95*.0001)
        if technical_max>1:raise ValueError('Physical rate domain exceeded; no hidden clipping or TEST retuning')
        p=dest.parent/(split+'.npz');np.savez_compressed(p,evidence=e,labels=labels,noise=noise,source_ids=ids)
        new_case['splits'][split]=dict(relative_path=p.relative_to(output).as_posix(),sha256=sha(p),n=len(rows),gain8_max_step_probability=technical_max,diagnostic_accuracy_computed=False)
        checks.append(dict(split=split,n=len(rows),independent_transform_verified=True,maximum_step_probability=technical_max))
        write(output/'manifest.json',manifest);del features,data,independent,e
    if sha(output/'visual_train_selection.json')!=locked_digest:raise ValueError('Evaluation preparation modified TRAIN lock')
    manifest['status']='prepared';write(output/'manifest.json',manifest);capsule=EvidenceCapsule(output,sha(output/'manifest.json'),task,selected['checkpoint_sha256'])
    proof=dict(schema='balanced_memory_capsule_preparation_v1',status='prepared_not_submitted',task=task,code_sha256=sha(__file__),
        selection_report=str(selection_path),selection_report_sha256=sha(selection_path),selection_lock_sha256=locked_digest,manifest_sha256=sha(output/'manifest.json'),
        preserved_cases=list(old.cases),new_case=name,case_count=len(capsule.cases),unchanged_parent_payloads=original_copies,checks=checks,
        snn_training=False,neural_simulations=0,test_used_for_selection=False,human_data_used=False,zero_input_preserved=True,wall_seconds=time.monotonic()-started,goal_complete=False)
    write(output/'preparation.json',proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('selection','parent','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=prepare(a.selection,a.parent,a.output)
    print(json.dumps(dict(status=r['status'],cases=r['case_count'],checks=r['checks'],new_case=r['new_case'],goal_complete=False)))
