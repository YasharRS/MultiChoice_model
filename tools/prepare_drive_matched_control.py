"""Prepare one TRAIN-mean-matched Wang gain per frozen human connector.

This changes an explicit task-wide sensory gain, never the immutable visual
q95, any SNN/connector weights, or the input separately for an image/noise.
No fitting, target responses, or new Kaggle execution occurs here.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule
from tools.kaggle_parallel_vision import write_json


def require(value,message):
    if not value:
        raise ValueError(message)


def binding(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(ref):
    require(binding(ref['path'])==ref,'Immutable mean-drive input changed')
    return read(ref['path'])


def matched_gain(reference,evidence,samples,indices,widths,original_gain,visual_q95):
    reference,evidence=np.asarray(reference),np.asarray(evidence)
    require(reference.shape==evidence.shape and reference.ndim==3 and reference.shape[1]==30 and len(samples)==len(reference),
            'Original aligned temporal evidence arrays required')
    require(len(indices)==len(set(indices)) and all(type(i) is int and 0<=i<len(samples) for i in indices),
            'Unique ownTRAIN source rows required')
    require(original_gain>0 and visual_q95>0 and np.isclose(np.sum(widths),1.),'Original positive gain/visual q95/one-second window required')
    k=reference.shape[2];groups={}
    for i in indices:
        s=samples[i];groups.setdefault((s['label'],float(s['noise_level'])),[]).append(i)
    require(len(groups)==5*k and {g[0] for g in groups}==set(range(k)),'All classes/five original noises required within TRAIN')
    weights=np.zeros(len(samples))
    for ids in groups.values():
        sources={samples[i]['source_id'] for i in ids}
        require(len(sources)==len(ids),'A TRAIN source/noise occurs twice')
        weights[ids]=1/(len(groups)*len(ids))
    chosen=np.array(indices)
    require(np.isfinite(reference[chosen]).all() and np.isfinite(evidence[chosen]).all() and
            (reference[chosen]>=0).all() and (evidence[chosen]>=0).all(),'Finite raw nonnegative TRAIN evidence required')
    reference_total=np.sum(reference*np.asarray(widths)[None,:,None],axis=(1,2))
    evidence_total=np.sum(evidence*np.asarray(widths)[None,:,None],axis=(1,2))
    mean_reference=float(np.sum(reference_total[chosen]*weights[chosen]))
    mean_head=float(np.sum(evidence_total[chosen]*weights[chosen]))
    require(mean_reference>0 and mean_head>mean_reference,'A demonstrated excess-drive human head is required for this control')
    gain=float(original_gain*mean_reference/mean_head)
    rate=40/visual_q95
    require(np.isclose(gain*rate*mean_head,original_gain*rate*mean_reference,rtol=1e-12,atol=1e-10),
            'One scalar failed to match the original TRAIN mean physical drive')
    return dict(original_task_gain=float(original_gain),matched_task_gain=gain,
                original_visual_q95=float(visual_q95),original_reference_mean_physical_Hz=rate*original_gain*mean_reference,
                original_human_head_mean_physical_Hz=rate*original_gain*mean_head,
                matched_human_head_mean_physical_Hz=rate*gain*mean_head,
                TRAIN_images=len(indices),TRAIN_sources=len({samples[i]['source_id'] for i in indices}),
                TRAIN_indices=sorted(indices),weighting='equalclass_noise_then_source',
                q95_replaced=False,image_specific_normalization=False,noise_specific_gain=False,
                learning_outcomes_used=False)


def link_payload(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    root=(ROOT.parent/'work').resolve()
    require(source.is_relative_to(root) and destination.is_relative_to(root),'Only checked in-workspace immutable input links allowed')
    destination.parent.mkdir(parents=True,exist_ok=True)
    os.link(source,destination)
    require(os.path.samefile(source,destination) and sha(source)==sha(destination),'Linked immutable payload differs')


def prepare(registration,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each preparation')
    reg=read(registration)
    require(reg['schema']=='registered_TRAIN_mean_drive_matched_input_control_v1' and sha(__file__)==reg['source_sha256'],
            'Explicit new gain-control registration required')
    review=bound(reg['native_TRAIN_review']);diagnostic=bound(reg['transfer_diagnostic']);independent=bound(reg['independent_choice_review'])
    require(review['status']==diagnostic['status']==independent['status']=='verified','Actual native failure localization required')
    inputs=bound(reg['inputs']);original=bound(reg['capsule_preparation']);cpu_review=bound(reg['connector_TRAIN_review'])
    output.mkdir();tasks={}
    for task,spec in inputs['tasks'].items():
        plan=bound(spec);features=plan['features'];family=reg['objective_family_by_task'][task]
        bound(original['tasks'][task]['manifest'])
        source=Path(original['tasks'][task]['manifest']['path']).parent
        # The old preparation identifies its explicit capsule in a task record.
        manifest=read(source/'manifest.json');checkpoint=manifest['identity']['checkpoint_sha256']
        cap=DriveTimeEvidenceCapsule(source,sha(source/'manifest.json'),task,checkpoint)
        selected=sorted(c for c in cap.human_contexts if c.endswith('__'+family))
        qualified={c['context']+'__'+c['family'] for c in cpu_review['records'] if c['task']==task and c['native_probe_eligible']}
        require(set(selected)<=qualified and len(selected)==reg['expected_contexts'][task], 'Only the fixed CPU-qualified head family may enter')
        parent=output/task;root=parent/'human_evidence';root.mkdir(parents=True)
        base=source.parent/'evidence_inputs'
        for p in base.rglob('*'):
            if p.is_file():
                link_payload(p,parent/'evidence_inputs'/p.relative_to(base))
        require(binding(features['phi']['path'])==features['phi'] and binding(features['prior']['path'])==features['prior'],
                'Original frozen basis/visual head changed')
        phi=np.load(features['phi']['path'],mmap_mode='r');prior=np.load(features['prior']['path'])
        reference=np.maximum(phi@prior,0)
        np.testing.assert_allclose(reference,cap.base.arrays['causal-kernel']['test_noisy'],rtol=0,atol=1e-10)
        calibrated={}
        for name in selected:
            case=cap.human_contexts[name];allowed=set(case['allowed_TRAIN_source_ids'])
            indices=[i for i,s in enumerate(features['samples']) if s['source_id'] in allowed]
            result=matched_gain(reference,cap.arrays[name]['test_noisy'],features['samples'],indices,
                                features['lengths_s'],features['native_gain'],features['baseline_scale95'])
            result.update(context=case['context'],family=family,mapping_sha256=case['mapping_sha256'],
                          evidence_sha256=case['evidence_sha256'],TRAIN_signature=case['ownTRAIN_signature_sha256'])
            maximum=float(cap.arrays[name]['test_noisy'].max()*40*result['matched_task_gain']/features['baseline_scale95']*.0001)
            require(maximum<1,'Matched gain violates physical Poisson domain; never silently clip')
            result['maximum_Poisson_step_probability']=maximum;calibrated[name]=result
            for field in ('head_path','evidence_path'):
                link_payload(source/case[field],root/case[field])
        subset=dict(manifest,contexts={name:manifest['contexts'][name] for name in selected})
        write_json(root/'manifest.json',subset)
        DriveTimeEvidenceCapsule(root,sha(root/'manifest.json'),task,checkpoint)
        tasks[task]=dict(capsule_manifest=binding(root/'manifest.json'),original_capsule=binding(source/'manifest.json'),
                         contexts=calibrated,static_visual_q95_unchanged=True,head_weights_unchanged=True,
                         family=family,pilot_data_paths=15*int(task[0])*len(selected))
        write_json(parent/'gain_calibration.json',tasks[task])
    result=dict(schema='prepared_TRAIN_mean_drive_matched_control_inputs_v1',status='prepared_not_uploaded_not_submitted',
                registration=binding(registration),tasks=tasks,expected_new_native_paths=sum(t['pilot_data_paths'] for t in tasks.values()),
                new_fits=0,new_native_paths=0,raw_human_records_or_targets_included=False,held_human_outcomes_read=False,
                actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
                prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=prepare(a.registration,a.output)
    print(dict(status=result['status'],paths=result['expected_new_native_paths'],new_fits=0))
