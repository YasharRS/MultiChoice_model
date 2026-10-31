"""Verify preserved learning checkpoints before a new Vision -> Wang study.

Source/weight verification is distinct from independent re-extraction and human
validation. A worker's visual nomination is never called a human-fit success.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact


def compare_layers(state,reference):
    import torch
    changes={}
    for layer in (1,2,3):
        key=f'conv{layer}.weight';value=state[key]
        if value.shape!=reference[key].shape or not bool(torch.isfinite(value).all()) or bool(((value<0)|(value>1)).any()):
            raise ValueError('Wrong/nonfinite/unbounded convolution weights')
        alias=f'stdp{layer}.conv_layer.weight'
        if alias in state and not torch.equal(value,state[alias]):raise ValueError('Convolution/STDP aliases conflict')
        changed=int(torch.count_nonzero(value!=reference[key]).item())
        changes[str(layer)]=dict(changed_values=changed,values=value.numel(),
            changed_fraction=changed/value.numel(),mean_absolute_change=float((value-reference[key]).abs().mean()),
            exact_boundary_fraction=float(((value==0)|(value==1)).float().mean()))
        if layer<3 and changed:raise ValueError('A frozen lower layer changed')
    return changes


def collect(jobs,state,weights_root,output):
    import torch
    torch.set_num_threads(1)
    from vision.model import VisionModel
    from vision.config import get_task
    from vision.checkpoints import load_evaluation_checkpoint,state_sha256
    jobs,state,weights_root,output=map(Path,(jobs,state,weights_root,output))
    if output.exists():raise FileExistsError('Keep every checkpoint review immutable')
    manifest=read(jobs);deployment=read(state)
    if manifest['stage']!='research_matched_snn' or manifest['run_id']!=deployment['run_id']:raise ValueError('Wrong training batch')
    result=dict(schema='verified_matched_snn_checkpoints_v1',status='partial',jobs_manifest=str(jobs.resolve()),
        jobs_manifest_sha256=sha(jobs),tasks={},layer_audit=None,
        human_fit_accepted=False,wang_simulated=False,test_used_for_selection=False,
        visual_diagnostics='Worker-reported nomination; independent feature/probe extraction still required')
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']]
        p=state.parent/'artifact_inventory'/(job['job']+'.json')
        if not p.exists():continue
        inv=read(p)
        if (not inv.get('backup_complete') or inv.get('ref')!=job['kernel_slug'] or inv.get('version_number')!=1
                or saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug']):continue
        # Verify the exact bundle that ran, including the training producer.
        bundle=Path(job['bundle_path'])
        if sha(bundle)!=job['bundle_sha256']:raise ValueError('Submitted code bundle changed')
        with zipfile.ZipFile(bundle) as archive:
            source=json.loads(archive.read('source_manifest.json'))
            for name,digest in source['files'].items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Training bundle member changed')
            remote_source=artifact(inv,'research_code/vision/balanced_retraining.py')
            if remote_source.read_bytes()!=archive.read('vision/balanced_retraining.py'):raise ValueError('Published training code differs')
        report_path=artifact(inv,'research_outputs/learning/report.json');report=read(report_path)
        base=dict(ref=job['kernel_slug'],version=1,inventory=str(p.resolve()),inventory_sha256=sha(p),
            publication_files=inv['downloaded_files'],report_path=str(report_path),report_sha256=sha(report_path),
            source_bundle_sha256=sha(bundle))
        if job['operation']=='layer_audit':
            if report['schema']!='train_layer_information_audit_v1' or report['status']!='complete':raise ValueError('Incomplete layer audit')
            for task,entry in report['tasks'].items():
                if entry['checkpoint']['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task] or entry['zero_control']['events']!=0:
                    raise ValueError('Layer-audit checkpoint or blank control differs')
            result['layer_audit']=dict(base,status='verified_scope_and_sources',
                layer_probes=report['tasks'],interpretation=report['interpretation'])
            continue
        task=job['tasks'][0];spec=get_task(task);k=len(spec.classes)
        if (report['schema']!='matched_active_training_v1' or report['status'] not in ('complete','partial_budget')
                or report['checkpoint_origin']['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task]
                or report['job']!={key:value for key,value in job.items() if key!='notebook_sha256'}
                or report['activation_settings']!=job['training_initial_model_settings']
                or not report['all_lower_layer_hashes_unchanged'] or report['zero_control']['events']!=0
                or report['human_data_used'] or report['test_selection']):
            raise ValueError('Learning source, activation or scope differs')
        fit=set(report['training_sources']);valid=set(report['validation_sources']);probe=set(report['probe_sources'])
        if (fit&valid or not probe<=fit or len(fit|valid)!=(1122 if task=='3class' else 1496)
                or len(fit)!=report['training_count'] or len(valid)!=report['validation_count']):
            raise ValueError('Training-source separation/coverage differs')
        reference_model=VisionModel();origin=load_evaluation_checkpoint(reference_model,spec,weights_root,'cpu')
        if origin['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task]:raise ValueError('Local frozen origin differs')
        reference=reference_model.state_dict();snapshots=[]
        names=sorted(f['name'] for f in inv['files'] if f['name'].startswith('research_outputs/learning/') and f['name'].endswith('.net'))
        for name in names:
            path=artifact(inv,name);meta_path=artifact(inv,name[:-4]+'.json');meta=read(meta_path)
            if (meta['task']!=task or meta['classes']!=list(spec.classes) or meta['family']!=job['family']
                    or meta['weight_sha256']!=sha(path) or meta['model_settings']!=report['activation_settings']):
                raise ValueError('Snapshot task/settings/hash differs')
            payload=torch.load(path,map_location='cpu',weights_only=True)
            changes=compare_layers(payload,reference)
            model=VisionModel();model.load_state_dict(payload,strict=True)
            if state_sha256(model)!=meta['parameter_sha256']:raise ValueError('Snapshot parameter hash differs')
            for i in (1,2):
                digest=hashlib.sha256(payload[f'conv{i}.weight'].numpy().tobytes()).hexdigest()
                if digest!=report['frozen_layers'][str(i)] or digest!=meta['frozen_layers'][str(i)]:raise ValueError('Frozen-layer digest differs')
            snapshots.append(dict(name=name.rsplit('/',1)[1],path=str(path),sha256=sha(path),metadata_sha256=sha(meta_path),
                parameter_sha256=meta['parameter_sha256'],epoch=meta.get('epoch',meta['cursor']['epoch']),
                changed_layers=changes,visual_diagnostic=meta.get('diagnostic'),worker_selected=name.endswith('/best.net')))
        if not {'best.net','last.net'}<={r['name'] for r in snapshots}:raise ValueError('Missing recoverable best/last weights')
        best=next(r for r in snapshots if r['worker_selected'])
        import numpy as np
        winners=np.asarray(report['policy']['winner_counts'],dtype=float)
        mapping=np.asarray(report['policy']['mapping'],dtype=int)
        assigned=np.bincount(mapping,weights=winners,minlength=k)
        proportions=winners/winners.sum() if winners.sum() else np.zeros_like(winners)
        positive=proportions[proportions>0]
        competition=dict(active_channels=int(np.count_nonzero(winners)),channels=len(winners),
            dominant_channel_fraction=float(proportions.max()),
            normalized_channel_entropy=float(-np.sum(positive*np.log(positive))/np.log(len(winners))) if len(positive) else 0.,
            assigned_class_winner_counts=assigned.astype(int).tolist(),
            interpretation='TRAIN learning competition only; not the Wang response distribution or a human-fit score')
        result['tasks'].setdefault(task,{})[job['family']]=dict(base,status='weight_sources_verified',
            completed_epochs=len(report['epochs']),training_outcome=report['status'],training_count=len(fit),validation_count=len(valid),
            baseline_visual_diagnostic=report['initial_diagnostic'],selected_visual_diagnostic=best['visual_diagnostic'],
            nominated_weights_actually_changed=best['changed_layers']['3']['changed_values']>0,
            snapshots=snapshots,policy=report['policy'],learning_competition=competition,
            next_gate='Independent TRAIN and presented-stimulus feature extraction, then full Wang and human validation')
    complete=sum(len(v) for v in result['tasks'].values())==4 and result['layer_audit'] is not None
    result.update(status='all_weight_sources_verified' if complete else 'available_weight_sources_verified',all_five_publications_verified=complete,
        goal_complete=False,human_model_promoted=False)
    output.mkdir(parents=True);write(output/'comparison.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','weights-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.weights_root,a.output)
    print(json.dumps(dict(status=r['status'],tasks={task:list(v) for task,v in r['tasks'].items()},layer_audit=r['layer_audit'] is not None)))
