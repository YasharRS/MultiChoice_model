"""Check new physical activations on the small local TRAIN-image mirror.

This is explicitly a mechanics audit, never a weight/threshold selection score.
The production workers retain strict full-dataset validation.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from behavioral.pilot.common import write
from vision.config import get_task
from vision.data import build_manifest
from vision.model import VisionModel
from vision.homeostatic_controls import IncomingMassVisionModel,cap_filter_sums_
from vision.checkpoints import load_evaluation_checkpoint,file_sha256
from vision.training_settings import configure_training_thresholds
from vision.research_training import Inputs


def run(data,weights,out,tasks=('3class','4class')):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(1);start=time.monotonic()
    report=dict(schema='local_homeostatic_initial_mechanics_v1',status='running',tasks={},
        no_training=True,human_fit_accepted=False,
        source_scope='PARTIAL local TRAIN mirror, up to two sources/class at clean/.86; mechanics only, no performance/nomination claim',
        started_at=datetime.now(timezone.utc).isoformat())
    try:
        for task in tasks:
            spec=get_task(task);settings=dict(conv1_t=5.,conv2_t=5.,conv3_t=10. if task=='3class' else 2.)
            original=VisionModel();origin=load_evaluation_checkpoint(original,spec,weights,'cpu');configure_training_thresholds(original,settings)
            modified=IncomingMassVisionModel() if task=='3class' else VisionModel()
            modified.load_state_dict(original.state_dict());modified.eval();configure_training_thresholds(modified,settings)
            intervention=(modified.configure_channel_thresholds(fraction=.5) if task=='3class' else
                cap_filter_sums_(modified.conv3.weight,float(modified.conv3.weight.detach().double().flatten(1).sum(1).mean())))
            assert all(torch.equal(original.state_dict()[f'conv{i}.weight'],modified.state_dict()[f'conv{i}.weight']) for i in (1,2))
            zero=modified.extract_conv3(torch.zeros(30,2,262,262,dtype=torch.uint8))
            assert not zero.events.any() and zero.events.shape==(30,400,15,15)
            partial=build_manifest(data/spec.data_subdir/'train',spec.classes,'train_clean');rows=[];missing_masks=[]
            for label in range(len(spec.classes)):
                kept=0
                for item in [r for r in partial if r.label==label]:
                    if kept==2:break
                    stem=item.source_id.split('/',1)[1];masks=list((data/'maps').rglob(stem+'-map.png'))
                    if not masks:
                        missing_masks.append(item.source_id);continue
                    if len({file_sha256(p) for p in masks})!=1:
                        raise ValueError('Local mechanics foreground mask ambiguous')
                    rows.append(dict(source_id=item.source_id,label=item.label,path=item.path,mask=str(masks[0]),original_manifest_path=item.path))
                    kept+=1
            if set(r['label'] for r in rows)!=set(range(len(spec.classes))):raise ValueError('Partial probe misses a class')
            loader=Inputs('gray_background',42);records=[]
            for level in (0.,.86):
                for row in rows:
                    if time.monotonic()-start>300:raise TimeoutError('Local mechanics probe exceeded300s')
                    spikes,label,audit=loader(row,level);a=original.extract_conv3(spikes);b=modified.extract_conv3(spikes)
                    if task=='3class':assert torch.equal(a.potentials,b.potentials)
                    else:assert bool(torch.all(b.potentials<=a.potentials+1e-5))
                    ac=a.events.sum((0,2,3));bc=b.events.sum((0,2,3))
                    record=dict(source_id=row['source_id'],label=label,noise=level,reference_events=int(ac.sum()),
                        modified_events=int(bc.sum()),reference_channels=int((ac>0).sum()),modified_channels=int((bc>0).sum()))
                    records.append(record);print(task,record,flush=True)
            report['tasks'][task]=dict(checkpoint_sha256=origin['checkpoint_sha256'],activation=settings,intervention=intervention,
                records=records,source_hashes=loader.hashes,zero_events=0,geometry=[30,400,15,15],
                lower_layers_exactly_unchanged=True,local_partial_count=len(partial),local_missing_masks=missing_masks)
            write(out/'audit.json',report)
        report['status']='passed'
    except Exception as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        report['wall_seconds']=time.monotonic()-start;write(out/'audit.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','weights','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=('3class','4class'),default=['3class','4class'])
    a=p.parse_args();run(a.data,a.weights,a.output,a.tasks)
