"""Prepare complete noisy-stimulus routing for classical intrinsic Wang fitting.

Read only human identity metadata, never outcomes. No optimization/submission
is performed by preparing these full-coverage, original-fold input contracts.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import argparse,csv,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import read,bind,BASE
from tools.kaggle_parallel_vision import write_json


def prepare(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every full-stimulus preparation')
    cpu,tick=time.process_time(),time.monotonic()
    spec=read(ROOT/'research/PROTECTED_KINETIC_IMAGE_SCOPE_20261104_v30.json')['paired_scope']
    if bind(spec['path'])!=spec:raise ValueError('Original frozen context scope changed')
    scope=read(spec['path']);protocol_spec=scope['protocol'];protocol=read(protocol_spec['path'])
    if bind(protocol_spec['path'])!=protocol_spec:raise ValueError('Original protocol changed')
    trials=protocol['dataset']
    if bind(trials['trials_path'])['sha256']!=trials['trials_sha256']:raise ValueError('Original human data changed')
    counts={t:Counter() for t in ('3class','4class')};people={t:set() for t in counts}
    with Path(trials['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            task=row['task']
            if task not in counts:raise ValueError('Unexpected original task')
            # Outcomes are neither parsed nor transported to GPU sources.
            key=row['source_id'],int(row['true_label_vision']),float(row['noise_level'])
            counts[task][key]+=1;people[task].add(row['subject_id'])
    output.mkdir(parents=True);tasks={}
    for task in counts:
        original=scope['tasks'][task]['original_capsule']
        if bind(original['path'])!=original:raise ValueError('Exact protected capsule changed')
        manifest=read(original['path']);root=Path(original['path']).parent
        if task=='3class':
            frozen=root.parent/'evidence_inputs/manifest.json';reference=read(frozen)
            if bind(frozen)['sha256']!=manifest['reference_manifest_sha256']:raise ValueError('Frozen visual metadata differs')
            sample_root=frozen.parent
        else:reference=manifest;sample_root=root
        sample_spec=reference['cases']['causal-kernel']['splits']['test_noisy']
        samples_path=sample_root/sample_spec['relative_path']
        if bind(samples_path)['sha256']!=sample_spec['sha256']:raise ValueError('Frozen stimulus manifest changed')
        with np.load(samples_path,allow_pickle=False) as z:
            samples=[dict(source_id=str(s),label=int(l),noise_level=float(n)) for s,l,n in zip(z['source_ids'],z['labels'],z['noise'])]
        wanted=540 if task=='3class' else 720
        if len(samples)!=wanted or len(people[task])!=20 or sum(counts[task].values())!=wanted*20:raise ValueError('All original stimuli/20people required')
        seen=set();aligned=[]
        for i,row in enumerate(samples):
            key=row['source_id'],int(row['label']),float(row['noise_level'])
            if key in seen or counts[task][key]!=20:raise ValueError('Each exact presented stimulus needs all20original human observations')
            seen.add(key);aligned.append(dict(index=i,source_id=key[0],label=key[1],noise_level=key[2]))
        if seen!=set(counts[task]):raise ValueError('Unmatched model or human stimulus')
        contexts={}
        for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context=grouping+'_'+str(fold['fold'])
                if grouping=='source':
                    train=set(fold['train_ids']);validation=set(fold['validation_ids'])
                    train_images=[s['index'] for s in aligned if s['source_id'] in train]
                    validation_images=[s['index'] for s in aligned if s['source_id'] in validation]
                    if set(train_images)&set(validation_images) or len(train_images)+len(validation_images)!=wanted:raise ValueError('Original source split no longer covers all stimuli')
                else:train_images=validation_images=list(range(wanted))
                contexts[context]=dict(train_signature=fold['train_signature'],train_human_rows=fold['train_rows'],
                    train_image_indices=train_images,validation_image_indices=validation_images,
                    subject_or_source_partition_in_original_protocol=True,held_behavior_not_for_optimizer=True)
        path=output/(task+'_stimulus_plan.json')
        write_json(path,dict(task=task,stimuli=aligned,contexts=contexts,raw_subject_rows_included=False))
        tasks[task]=dict(stimulus_plan=bind(path),original_capsule=original,images=wanted,human_observations=wanted*20,
            contexts=len(contexts),first_optimization_context='source_0',all_images_in_native_measurement_plan=True)
    result=dict(schema='prepared_classical_Wang_complete_presented_stimulus_fit_contract_v30',status='full_stimulus_alignment_verified_optimizer_not_started',
        recorded_at=datetime.now(timezone.utc).isoformat(),protocol=protocol_spec,source=bind(__file__),tasks=tasks,
        shared_classical_parameter_block=['tau_nmda_ms','nmda_conductance_scale','excitatory_tau_ms','inhibitory_tau_ms','background_scale','gaba_decay_ms'],
        initially_fixed='Exact taskprotected SNN/head/gain/contrast/w_plus/inhibition/readout. Six intrinsic parameters optimized jointly pertask/context; input/other parameters are later blocks,not omitted from the overallGoal.',
        optimizer='Bounded Powell direct search on actual full native J, compared with constrained noise-aware GP on the same six-dimensional domain/actual evaluation budget. PaperRoshan uses GP-BO,not Powell; no claim itsTable1fits allsix intrinsic constants.',
        execution_order='No human raw rows onGPU. Freeze physicalsource/control gates,remaining quota/storage and single finite evaluation controller. Full540/720native stimuli may be measured perpoint; optimizer reads only originalownTRAINmask. Finalall20grouprefit is samecohort reconstruction after selection.',
        new_GPU_jobs=0,new_neural_paths=0,new_fit_calls=0,human_outcomes_read=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=prepare(a.output);print(json.dumps(dict(status=r['status'],tasks=r['tasks'])))
