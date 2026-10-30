"""Authorize source-disjoint noisy VISUAL TRAIN inputs; no human data is read."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from vision.data import parse_noise_level,source_image_id
from vision.threshold_sweep import sample_identity


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def audit(inventory,sources,output):
    inventory,sources,output=map(Path,(inventory,sources,output));listing=read(inventory);source_inventory=read(sources)
    if output.exists():raise FileExistsError('Keep TRAIN source audits immutable')
    if listing['ref']!='yasharrs/eth-animal/32' or not listing['complete'] or not source_inventory['backup_complete']:
        raise ValueError('Pinned dataset inventory and preserved source/mask audit required')
    result=dict(schema='noise_visual_train_sources_v1',dataset_ref=listing['ref'],inventory_sha256=sha(inventory),
        canonical_source_audit_sha256=sha(sources),tasks={},human_data_read=False,test_images_used_for_training=False)
    for task in ('3class','4class'):
        data,_,origin=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        rows=data['samples']['train_clean'];allowed={r['source_id']:r['label'] for r in rows}
        forbidden={r['source_id'] for split in ('test_clean','test_noisy') for r in data['samples'][split]}
        if set(allowed)&forbidden:raise ValueError('Visual TRAIN/TEST source overlap')
        name=next(f['name'] for f in source_inventory['files'] if f['name'].endswith('/'+task+'_sources.json'))
        canonical=json.loads(artifact(sources,name).read_text())
        if {r['source_id']:r['label'] for r in canonical}!=allowed:raise ValueError('Canonical mask audit differs from original clean TRAIN')
        source_digest=digest([[r['source_id'],r['label'],r['source_sha256'],r['mask_sha256']] for r in canonical])
        record=dict(classes=data['classes'],source_ids=[r['source_id'] for r in rows],forbidden_source_ids=sorted(forbidden),
            canonical_source_digest=source_digest,clean_sample_order_sha256=sample_identity(rows),sources=len(rows),training_rows=len(rows)*6,
            checkpoint_sha256=origin['checkpoint_sha256'],parameter_sha256=data['provenance']['parameter_sha256'],noise_levels=[.68,.74,.8,.86,.92])
        if task=='4class':
            files=sorted((f for f in listing['files'] if f['name'].startswith('4-class/4-class/train_noisy/')),key=lambda f:f['name'])
            groups={key:{} for key in allowed}
            for item in files:
                parts=item['name'].split('/');cls=parts[3];source=source_image_id(parts[-1],cls);level=parse_noise_level(parts[-1])
                if source not in allowed or source in forbidden or cls!=data['classes'][allowed[source]]:raise ValueError('TRAIN noisy source/label leakage')
                if level in groups[source]:raise ValueError('Duplicate noise derivative within a TRAIN source')
                groups[source][level]=item['name']
            if len(files)!=len(rows)*6 or any(set(g)!={0.,.68,.74,.8,.86,.92} for g in groups.values()):raise ValueError('Incomplete TRAIN noisy levels or originals')
            record.update(noisy_origin='existing_eth_animal_v32_train_noisy',existing_files_digest=digest([[f['name'],f['totalBytes']] for f in files]),
                existing_file_count=len(files),noisy_files=len(rows)*5)
        else:record.update(noisy_origin='new_TRAIN_only_masked_gray_noise',generator=dict(mode='cumulative',seed=42,gray=127,jpeg_quality=95,seed_uses_absolute_path=False))
        result['tasks'][task]=record
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','sources','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.inventory,a.sources,a.output);print(json.dumps({k:dict(sources=v['sources'],rows=v['training_rows'],origin=v['noisy_origin']) for k,v in r['tasks'].items()}))
