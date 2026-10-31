"""Verify published learning-control weights separately from human fit quality."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact
from tools.collect_matched_snn import compare_layers


def collect(manifests,weights,output):
    import numpy as np
    import torch
    from vision.model import VisionModel
    from vision.config import get_task
    from vision.checkpoints import load_evaluation_checkpoint,state_sha256
    torch.set_num_threads(1)
    if output.exists():raise FileExistsError('Preserve every independent weight review')
    result=dict(schema='verified_learning_controls_v1',status='partial',cases=[],pending=[],
        human_fit_accepted=False,wang_simulated=False,
        visual_diagnostics='Worker-reported TRAIN-source nomination; independent extraction still required')
    for manifest_path in manifests:
        manifest=read(manifest_path)
        if manifest['stage'] not in ('research_plasticity_competition','research_homeostatic_snn','research_multiwinner_snn'):raise ValueError('Unregistered learning controls')
        state_path=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json';state=read(state_path)
        for job in manifest['jobs']:
            inv_path=state_path.parent/'artifact_inventory'/(job['job']+'.json')
            if not inv_path.exists():result['pending'].append(job['kernel_slug']);continue
            inv=read(inv_path);saved=state['jobs'][job['job']]
            if saved.get('status') not in ('COMPLETE','ERROR') or not inv.get('backup_complete'):
                result['pending'].append(job['kernel_slug']);continue
            if inv['version_number']!=1 or saved['version_number']!=1 or inv['ref']!=job['kernel_slug'] or saved['ref']!=job['kernel_slug']:
                raise ValueError('Published notebook version differs')
            if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Submitted code archive changed')
            with zipfile.ZipFile(job['bundle_path']) as z:
                source=json.loads(z.read('source_manifest.json'))
                for name,digest in source['files'].items():
                    if hashlib.sha256(z.read(name)).hexdigest()!=digest or artifact(inv,'research_code/'+name).read_bytes()!=z.read(name):
                        raise ValueError('Published learning code differs')
            report_path=artifact(inv,'research_outputs/learning/report.json');r=read(report_path)
            task=job['tasks'][0];spec=get_task(task);k=len(spec.classes)
            if (r['job']!={key:value for key,value in job.items() if key!='notebook_sha256'}
                    or r['checkpoint_origin']['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task]
                    or r['human_data_used'] or r['test_selection'] or not r['all_lower_layer_hashes_unchanged']
                    or r['activation_settings']!=job['training_initial_model_settings'] or r['zero_control']['events']!=0):
                raise ValueError('Training scope/checkpoint/activation differs')
            base=dict(ref=job['kernel_slug'],version=1,task=task,variant=job['plasticity_variant'],
                source_bundle_sha256=job['bundle_sha256'],inventory=str(inv_path.resolve()),inventory_sha256=sha(inv_path),
                downloaded_files=inv['downloaded_files'],report=str(report_path),report_sha256=sha(report_path),
                worker_status=r['status'],human_fit_accepted=False)
            if saved['status']=='ERROR':
                if r['status']!='failed':raise ValueError('Remote failure lacks a matching explicit failed result')
                result['cases'].append(dict(base,status='failed_preserved_excluded',error=r.get('error'),snapshots=[]));continue
            if r['status'] not in ('complete','partial_budget'):raise ValueError('Unknown training outcome')
            fit=set(r['training_sources']);valid=set(r['validation_sources']);probe=set(r['probe_sources'])
            if fit&valid or not probe<=fit or len(fit|valid)!=(1122 if task=='3class' else 1496):raise ValueError('Wrong source coverage/separation')
            original=VisionModel();origin=load_evaluation_checkpoint(original,spec,weights,'cpu');reference=original.state_dict()
            if origin['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task]:raise ValueError('Local original checkpoint differs')
            thresholds=None
            if job['plasticity_variant'] in ('incoming_mass_threshold','multiwinner_class_modulated'):
                v=original.conv3.weight.detach().double().flatten(1).sum(1)*.5
                thresholds=torch.minimum(v,torch.full_like(v,r['activation_settings']['conv3_t'])).float()
                tm=r['channel_thresholds']
                if not np.array_equal(np.array(tm['values'],dtype=np.float32),thresholds.numpy()) or hashlib.sha256(thresholds.numpy().tobytes()).hexdigest()!=tm['sha256']:
                    raise ValueError('Physical channel thresholds differ from frozen INITIAL masses')
            snapshots=[]
            for entry in inv['files']:
                name=entry['name']
                if not name.startswith('research_outputs/learning/') or not name.endswith('.net'):continue
                path=artifact(inv,name);meta=read(artifact(inv,name[:-4]+'.json'))
                if meta['weight_sha256']!=sha(path) or meta['model_settings']!=r['activation_settings'] or meta['classes']!=list(spec.classes) or meta['task']!=task:
                    raise ValueError('Weight metadata/hash differs')
                if thresholds is not None and meta.get('channel_thresholds')!=r['channel_thresholds']:raise ValueError('Snapshot threshold identity changed')
                payload=torch.load(path,map_location='cpu',weights_only=True);changes=compare_layers(payload,reference)
                model=VisionModel();model.load_state_dict(payload,strict=True)
                if state_sha256(model)!=meta['parameter_sha256']:raise ValueError('Weight parameter digest differs')
                for layer in (1,2):
                    if hashlib.sha256(payload[f'conv{layer}.weight'].numpy().tobytes()).hexdigest()!=r['frozen_layers'][str(layer)]:raise ValueError('Frozen layer digest differs')
                if job['plasticity_variant']=='synaptic_budget':
                    cap=float(reference['conv3.weight'].double().flatten(1).sum(1).mean())
                    if bool((payload['conv3.weight'].double().flatten(1).sum(1)>cap+max(1e-6,cap*1e-6)).any()):raise ValueError('Saved weights exceeded registered synaptic cap')
                snapshots.append(dict(name=Path(name).name,path=str(path),sha256=sha(path),parameter_sha256=meta['parameter_sha256'],
                    epoch=meta.get('epoch',meta['cursor']['epoch']),trained=meta.get('trained'),
                    changed_layers=changes,worker_selected=name.endswith('/best.net'),diagnostic=meta.get('diagnostic')))
            if not {'best.net','last.net'}<={s['name'] for s in snapshots}:raise ValueError('Best/last recovery weights missing')
            policy=r['policy'];counts=np.asarray(policy['winner_counts'],dtype=float);mapping=np.asarray(policy['mapping'])
            if counts.shape!=(400,) or mapping.shape!=(400,) or mapping.min()<0 or mapping.max()>=k or (counts<0).any():raise ValueError('Invalid learning competition ledger')
            totals=policy['totals']
            if int(counts.sum())!=totals.get('correct',0)+totals.get('wrong',0):raise ValueError('Learning winner/update ledger differs')
            p=counts/counts.sum() if counts.sum() else np.zeros_like(counts);positive=p[p>0]
            competition=dict(active_channels=int((counts>0).sum()),channels=400,dominant_channel_fraction=float(p.max()),
                normalized_channel_entropy=float(-(positive*np.log(positive)).sum()/np.log(400)),
                assigned_class_winner_counts=np.bincount(mapping,weights=counts,minlength=k).astype(int).tolist(),
                scope='TRAIN plasticity winners, not inference spike count or Wang response bias')
            selected=next(s for s in snapshots if s['worker_selected'])
            result['cases'].append(dict(base,status='weight_sources_verified',completed_epochs=len(r['epochs']),
                snapshots=snapshots,initial_diagnostic=r['initial_diagnostic'],selected_diagnostic=selected['diagnostic'],
                channel_thresholds=r.get('channel_thresholds'),learning_competition=competition,
                next_gate='Independent fixed-weight extraction then full Wang and grouped human choice,DT,RT,confidence validation'))
    result['status']='all_available_publications_reviewed' if not result['pending'] else 'available_publications_reviewed'
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',nargs='+',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.weights,a.output)
    print(json.dumps(dict(status=r['status'],reviewed=[dict(ref=c['ref'],status=c['status']) for c in r['cases']],pending=r['pending'])))
