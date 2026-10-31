"""Lock independently reviewed TRAIN nominees before materializing TEST inputs.

TEST labels are alignment metadata only. No TEST accuracy is computed and no
model, scale, envelope or candidate is changed after the visual-TRAIN lock.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,copy,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.causal_calibration import CausalCalibratedEvidenceModel
from bridge.activation_data import load_activation_test
from bridge.evidence_capsule import EvidenceCapsule


def selection(study,parent):
    study,parent=map(Path,(study,parent));source=read(parent/'manifest.json');old_lock=read(parent/'visual_train_selection.json')
    if (source['status']!='prepared' or source['human_data_included'] or source['test_training']
            or sha(parent/'visual_train_selection.json')!=source['selection_sha256'] or old_lock['test_used_for_selection'] or old_lock['human_outcomes_used']):
        raise ValueError('Immutable visual-TRAIN-only parent required')
    chosen={};bindings={}
    for task in ('3class','4class'):
        path=study/task/'comparison.json';report=read(path);review_path=study/f'review_{task}/verification.json';review=read(review_path)
        if (report['status']!='complete' or report['bank_sha256']!=sha(parent/'manifest.json')
                or review['status']!='verified' or review['source_sha256']!=sha(path)
                or review['code_sha256']!=sha(ROOT/'tools/review_causal_train_evidence.py')
                or any(report[key] for key in ('uses_human_data','uses_test_features','uses_test_labels','snn_training'))
                or any(not r['full_train_gain8_valid'] for r in review['exports'])):
            raise ValueError('Complete independently verified TRAIN calibration required')
        if [r['id'] for r in report['nominees']]!=[r['id'] for r in review['nominees']]:raise ValueError('TRAIN nominee lock differs')
        chosen[task]={'reference-global-temporal':copy.deepcopy(old_lock['selection'][task]['reference-global-temporal'])}
        for entry in report['exports']:
            model_path=Path(entry['path']);model=CausalCalibratedEvidenceModel.load(model_path)
            if sha(model_path)!=entry['sha256'] or sha(model_path.with_suffix('.json'))!=entry['metadata_sha256']:raise ValueError('TRAIN-selected mapper changed')
            nominee=next(c for c in report['nominees'] if c['id']==entry['id']);base=source['tasks'][task]['cases'][nominee['base_case']]
            if tuple(source['tasks'][task]['classes'])!=model.classes or model.fit_manifest['base_mapping_sha256']!=base['mapping_sha256']:
                raise ValueError('Mapping class/base identity differs')
            chosen[task][entry['id']]=dict(model_sha256=entry['sha256'],metadata_sha256=entry['metadata_sha256'],family=model.family,
                representation=model.representation,temporal=model.temporal,threshold=base['threshold'],mode=model.fit_manifest['drive_mode'],
                class_rms_beta=model.fit_manifest['class_rms_beta'],time_power=model.fit_manifest['time_power'],
                model_path=str(model_path.resolve()),base_case=nominee['base_case'],positive_scale95=model.positive_scale95)
        bindings[task]=dict(report_path=str(path.resolve()),report_sha256=sha(path),review_path=str(review_path.resolve()),review_sha256=sha(review_path))
    return dict(schema='locked_causal_train_selection_v1',selection=chosen,bindings=bindings,test_used_for_selection=False,
        human_outcomes_used=False,conditional_visual_train_cv=True,new_snn_training=False,
        parent_selection_sha256=source['selection_sha256'],parent_manifest_sha256=sha(parent/'manifest.json'))


def prepare(study,parent,round_id,output):
    study,parent,output=(Path(p).resolve() for p in (study,parent,output))
    if output.exists():raise FileExistsError('Never overwrite a prepared sensory bank')
    lock=selection(study,parent);old=read(parent/'manifest.json');output.mkdir(parents=True)
    # Written before the first TEST-feature reader is called.
    write(output/'visual_train_selection.json',lock);digest=sha(output/'visual_train_selection.json')
    manifest=copy.deepcopy(old);manifest.update(status='preparing',round_id=round_id,selection_sha256=digest,
        parent_sensory_manifest=str(parent/'manifest.json'),parent_sensory_manifest_sha256=sha(parent/'manifest.json'),
        connector_revision='causal_train_class_gains_and_time_envelope',conditional_train_study=str(study),
        human_data_included=False,wang_simulated=False,test_training=False,tasks={})
    for task,entries in lock['selection'].items():
        source=old['tasks'][task];manifest['tasks'][task]={key:copy.deepcopy(source[key]) for key in ('classes','checkpoint_sha256','parameter_sha256')}
        cases=manifest['tasks'][task]['cases']={}
        reference=copy.deepcopy(source['cases']['reference-global-temporal']);cases['reference-global-temporal']=reference
        ref_dir=output/Path(reference['mapping_relative_path']).parent;ref_dir.mkdir(parents=True,exist_ok=True)
        paths=[reference['mapping_relative_path'],str(Path(reference['mapping_relative_path']).with_suffix('.json')),
               *[s['relative_path'] for s in reference['splits'].values()]]
        for relative in paths:
            target=output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(parent/relative,target)
        loaded={}
        for name,chosen in entries.items():
            if name=='reference-global-temporal':continue
            model_path=Path(chosen['model_path']);model=CausalCalibratedEvidenceModel.load(model_path);base=source['cases'][chosen['base_case']]
            folder=output/task/name;folder.mkdir(parents=True)
            for p in (model_path,model_path.with_suffix('.json')):shutil.copy2(p,folder/('mapping'+p.suffix))
            case=dict(threshold=base['threshold'],profile=base['profile'],activation_settings=base['activation_settings'],family=model.family,
                temporal=model.temporal,representation=model.representation,mapping_relative_path=(folder/'mapping.npz').relative_to(output).as_posix(),
                mapping_sha256=sha(model_path),mapping_metadata_sha256=sha(model_path.with_suffix('.json')),positive_scale95=model.positive_scale95,
                drive_mode=model.fit_manifest['drive_mode'],class_rms_beta=model.fit_manifest['class_rms_beta'],time_power=model.fit_manifest['time_power'],
                alpha=model.alpha,training_scope='clean_and_noisy_visual_TRAIN_only',base_case=chosen['base_case'],
                activation_test_proof_sha256=old['activation_test_proof_sha256'],training_binding=lock['bindings'][task],splits={})
            cases[name]=case
            for split in ('test_clean','test_noisy'):
                key=model.representation,split
                if key not in loaded:loaded[key]=load_activation_test(old['activation_test_proof'],task,split,model.representation)
                data=loaded[key];rows=data['samples'];provenance=data['provenance']
                if any(provenance[key]!=model.fit_manifest['provenance'][key] for key in ('checkpoint_sha256','parameter_sha256','profile','activation_settings','threshold')):
                    raise ValueError('TEST features differ from frozen TRAIN activation identity')
                e=model.transform(data['arrays'][model.representation]);labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);ids=np.array([r['source_id'] for r in rows])
                if e.shape!=(len(rows),30,len(model.classes)) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Invalid causal evidence tensor')
                path=folder/(split+'.npz');np.savez_compressed(path,evidence=e,labels=labels,noise=noise,source_ids=ids)
                case['splits'][split]=dict(relative_path=path.relative_to(output).as_posix(),sha256=sha(path),n=len(rows),
                    gain8_max_step_probability=float(e.max()*320/model.positive_scale95*.0001),diagnostic_accuracy_computed=False)
                write(output/'manifest.json',manifest)
        del loaded
    if sha(output/'visual_train_selection.json')!=digest:raise ValueError('TEST materialization changed TRAIN selection')
    manifest['status']='prepared';write(output/'manifest.json',manifest)
    for task,spec in manifest['tasks'].items():EvidenceCapsule(output,sha(output/'manifest.json'),task,spec['checkpoint_sha256'])
    write(output/'preparation.json',dict(status='prepared_not_submitted',selection_sha256=digest,manifest_sha256=sha(output/'manifest.json'),
        all_tasks_validated=True,snn_training=False,human_fitting=False,classification_accuracy_used=False,original_recurrent_parameters_changed=False))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','parent','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--round-id',required=True);a=parser.parse_args();r=prepare(a.study,a.parent,a.round_id,a.output)
    print(json.dumps(dict(status=r['status'],cases={task:list(v['cases']) for task,v in r['tasks'].items()},submitted=False)))
