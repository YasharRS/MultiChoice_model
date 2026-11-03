"""Read-only weight/C audit and frozen single-image potential/first-event figures."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,gc,json,math,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image
from vision.model import VisionModel
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.preprocessing import S1Transform
from vision.checkpoints import state_sha256
from tools.native_step_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json


def mosaic(slices,columns=4):
    slices=np.asarray(slices);n,h,w=slices.shape;rows=math.ceil(n/columns)
    result=np.full((rows*(h+1)-1,columns*(w+1)-1),np.nan)
    for i,sl in enumerate(slices):result[(i//columns)*(h+1):(i//columns)*(h+1)+h,(i%columns)*(w+1):(i%columns)*(w+1)+w]=sl
    return result


def activity_figure(spec,records,output):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(14.4,6.2),gridspec_kw=dict(width_ratios=[.8,1.25,1.25,1.1]))
    vmax=max(float(r['potentials'].max()) for r in records);emax=max(1,max(int(r['events'].max()) for r in records))
    for row,record in enumerate(records):
        image,pot,events,voltage=axes[row]
        with Image.open(record['input']['path']) as im:image.imshow(im.convert('L'),cmap='gray',vmin=0,vmax=255)
        image.axis('off');image.set_title('Clean' if row==0 else 'Noise 0.92')
        im=pot.imshow(record['potentials'].T,aspect='auto',origin='lower',cmap='viridis',vmin=0,vmax=max(vmax,1e-6),extent=[.5,30.5,-.5,399.5])
        fig.colorbar(im,ax=pot,pad=.02,fraction=.04);pot.set_title('Conv3 raw spatial-max potential');pot.set_ylabel('Channel (0–399)')
        im=events.imshow(record['events'].T,aspect='auto',origin='lower',cmap='magma',vmin=0,vmax=emax,extent=[.5,30.5,-.5,399.5])
        fig.colorbar(im,ax=events,pad=.02,fraction=.04);events.set_title('First events / channel / bin');events.set_ylabel('Channel (0–399)')
        voltage.plot(np.arange(1,31),record['trace'],color='#1f77b4',label='Raw potential')
        voltage.axhline(record['threshold'],color='#c0392b',linestyle='--',label='Saved threshold')
        if record['first_event_bin'] is not None:voltage.axvline(record['first_event_bin'],color='black',linestyle=':',label='One first event')
        voltage.set_ylim(0,max(record['threshold'],float(record['trace'].max()),1e-6)*1.15);voltage.grid(alpha=.2)
        c,y,x=record['neuron'];voltage.set_title(f'Example neuron: ch{c}, y{y}, x{x}',fontsize=9)
        voltage.text(.03,.04,f"{record['total_events']:,} spatial neurons fired\n{record['active_channels']}/400 channels active",transform=voltage.transAxes,fontsize=8)
        for ax in (pot,events,voltage):ax.set_xlabel('Ordered latency bin (not ms)')
    axes[0,3].legend(fontsize=7,loc='upper left')
    fig.suptitle(spec['id']+' | cow/cow1-090-000 | '+spec['profile'],fontsize=13)
    fig.text(.5,.012,'Frozen inference, no training. Potentials are model units, not mV. Spatial event counts are not Hz. Example neuron selected only for display.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.94]);path=output/(spec['id']+'_activity.png');fig.savefig(path,dpi=155);plt.close(fig)
    return bind(path)


def run(catalog):
    tick,cpu=time.monotonic(),time.process_time();catalog=Path(catalog).resolve();output=catalog.parent
    if (output/'report.json').exists():raise FileExistsError('Preserve every completed visualization')
    if shutil.disk_usage(ROOT.anchor).free<512*1024**2+80*1024**2:raise OSError('Preserve remote output save reserve first')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    entries=read_catalog=json.loads(catalog.read_text(encoding='utf8'))['entries'];stats=[];tiles={};figures=[];audit=[]
    paired=ROOT.parent/'work/iterative_human_fit/20261031t201300z/paired_learning_cache_inputs_01.json'
    paired_meta=json.loads(paired.read_text(encoding='utf8'))
    core=[e['id'] for task in ('3class','4class') for e in entries if e['task']==task and (e['current'] or e['kind']=='original')]
    for spec in entries:
        if bind(spec['checkpoint']['path'])!=spec['checkpoint']:raise ValueError('Saved checkpoint bytes changed')
        meta=bound(spec['metadata']) if spec['metadata'] else {}
        state=torch.load(spec['checkpoint']['path'],map_location='cpu',weights_only=True)
        for layer in (1,2,3):
            w=state[f'conv{layer}.weight'];alias=f'stdp{layer}.conv_layer.weight'
            if alias in state and not torch.equal(w,state[alias]):raise ValueError('Weight aliases disagree')
            a=w.double().numpy()
            if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('Finite bounded actual synapses required')
            per_filter=(a*(1-a)).reshape(len(a),-1).mean(axis=1);C=float(per_filter.mean())
            stats.append(dict(model=spec['id'],task=spec['task'],layer=layer,shape=list(a.shape),C=C,C_below_0_001=C<.001,
                exactly_zero_fraction=float((a==0).mean()),near_zero_fraction=float((a<.01).mean()),near_one_fraction=float((a>.99).mean()),
                filters_above_C_0_001=int((per_filter>=.001).sum()),filter_C_maximum=float(per_filter.max()),
                stop_c_enforced=spec['stop_c_enforced'],checkpoint=spec['checkpoint']))
            if spec['id'] in core:tiles[spec['id'],layer]=mosaic(a[:4,:2].reshape(-1,5,5) if layer==1 else a[:16,0])
        incoming='IncomingMassVisionModel' in spec['model_class']
        model=IncomingMassVisionModel() if incoming else VisionModel();model.load_state_dict(state,strict=True)
        for k,v in spec['model_settings'].items():setattr(model,k,float(v))
        channel=meta.get('channel_thresholds')
        if incoming:
            if channel is None and spec['kind']=='paired':channel=paired_meta['fixed_channel_thresholds']
            if not channel:raise ValueError('Restore saved physical thresholds, never recompute from trained weights')
            model.configure_channel_thresholds(saved=channel['values'])
            if model.channel_threshold_metadata()['sha256']!=channel['sha256']:raise ValueError('Saved threshold identity changed')
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        before=state_sha256(model)
        if meta.get('parameter_sha256') and meta['parameter_sha256']!=before:raise ValueError('Full saved model state differs')
        root=ROOT.parent/'work/dataset_review/eth_samples'/('3-class_sim/3-class_sim' if spec['task']=='3class' else '4-class/4-class')
        images=[root/'test/cow/cow1-090-000.png',root/'test_noisy/cow/cow1-090-000-0.92.jpg'];records=[]
        transform=S1Transform(spec['profile'],30)
        for condition,path in zip(('clean','noise092'),images):
            with Image.open(path) as image:encoded=transform(image)
            with torch.no_grad():activity=model.extract_conv3(encoded)
            if tuple(activity.potentials.shape)!=(30,400,15,15) or tuple(activity.events.shape)!=(30,400,15,15):raise ValueError('Registered Conv3 geometry changed')
            if (activity.events.sum(dim=0)>1).any():raise ValueError('Cumulative flags must not be counted as repeated spikes')
            potentials=activity.potentials.amax(dim=(-2,-1)).numpy();events=activity.events.sum(dim=(-2,-1)).numpy()
            thresholds=model.conv3_channel_thresholds if incoming else torch.full((400,),model.conv3_t)
            ratio=activity.potentials[-1]/thresholds[:,None,None]
            at=int(ratio.argmax());neuron=tuple(int(v) for v in np.unravel_index(at,(400,15,15)))
            trace=activity.potentials[(slice(None),*neuron)].numpy().copy();cross=np.flatnonzero(activity.events[(slice(None),*neuron)].numpy())
            record=dict(condition=condition,input=bind(path),input_spikes_sha256=__import__('hashlib').sha256(encoded.contiguous().numpy().tobytes()).hexdigest(),
                potentials=potentials.copy(),events=events.copy(),trace=trace,neuron=neuron,threshold=float(thresholds[neuron[0]]),
                first_event_bin=int(cross[0]+1) if len(cross) else None,total_events=int(activity.events.sum()),
                active_channels=int((activity.events.sum(dim=(0,2,3))>0).sum()))
            records.append(record)
            np.savez_compressed(output/(spec['id']+'_'+condition+'.npz'),potentials_spatial_max=potentials,
                first_event_counts=events,example_neuron=np.asarray(neuron),example_raw_potential=trace,
                saved_threshold=np.asarray(record['threshold']),cumulative_unique_neurons=activity.events.sum(dim=(1,2,3)).cumsum(dim=0).numpy())
            audit.append(dict(model=spec['id'],**{k:v for k,v in record.items() if k not in ('potentials','events','trace')},
                raw=bind(output/(spec['id']+'_'+condition+'.npz'))))
            del activity,encoded
        if state_sha256(model)!=before or bind(spec['checkpoint']['path'])!=spec['checkpoint']:raise ValueError('Frozen weights changed during illustration')
        figures.append(activity_figure(spec,records,output));del model,state,records;gc.collect()
        print(json.dumps(dict(model=spec['id'],status='frozen_weights_and_activity_saved')),flush=True)
    fig,axes=plt.subplots(len(core),3,figsize=(11.8,9.8))
    for row,name in enumerate(core):
        for col in range(3):
            im=axes[row,col].imshow(tiles[name,col+1],cmap='viridis',vmin=0,vmax=1);axes[row,col].axis('off')
            if row==0:axes[row,col].set_title(('Conv1: all 4 x 2 slices','Conv2: outputs 0–15, input 0','Conv3: outputs 0–15, input 0')[col],fontsize=10)
            if col==0:axes[row,col].text(-.04,.5,name,rotation=90,ha='right',va='center',transform=axes[row,col].transAxes,fontsize=9)
    fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.018,pad=.02,label='Actual synaptic weight (no per-filter rescaling)')
    fig.suptitle('Stored convolution kernels: original and current R-STDP checkpoints',fontsize=14)
    fig.subplots_adjust(top=.93,bottom=.035,left=.12,right=.87,hspace=.22,wspace=.12)
    path=output/'actual_weight_kernels.png';fig.savefig(path,dpi=180);plt.close(fig);figures.append(bind(path))
    fig,ax=plt.subplots(figsize=(11,5))
    for layer in (1,2,3):ax.plot(range(len(entries)),[s['C'] for s in stats if s['layer']==layer],'-o',label='Conv'+str(layer))
    ax.axhline(.001,color='#c0392b',linestyle='--',label='C = 0.001');ax.set_yscale('log');ax.set_xticks(range(len(entries)),[e['id'] for e in entries],rotation=35,ha='right',fontsize=8)
    ax.set_ylabel('C = mean[w(1 - w)] (log scale)');ax.set_title('Actual checkpoint saturation; not a guarantee of human fit');ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();path=output/'convergence_C_all_variants.png';fig.savefig(path,dpi=170);plt.close(fig);figures.append(bind(path))
    with (output/'C_statistics.csv').open('x',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=[n for n in stats[0] if n!='checkpoint']);writer.writeheader();writer.writerows({n:v for n,v in s.items() if n!='checkpoint'} for s in stats)
    report=dict(schema='verified_visual_weights_and_activity_illustration_v1',created_at=datetime.now(timezone.utc).isoformat(),catalog=bind(catalog),
        weights_unchanged=True,new_training=False,new_behavioral_fit=False,illustrative_images_not_model_selection=True,
        C_statistics=stats,activity=audit,figures=figures,source=bind(__file__),
        frozen_source_hashes={n:bind(ROOT/n)['sha256'] for n in ('vision/model.py','vision/homeostatic_controls.py','vision/preprocessing.py','vision/multiwinner_training.py','vision/training.py')},
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        interpretation='C is a global weight-polarization statistic. Low C can coexist with silent filters, biased class evidence or a poor behavioral fit. Recent R-STDP uses TRAIN validation/epoch stopping, not a C stopping rule. Potentials are raw model units, counts are actual first-crossing events, bins are not ms. Historical original examples use the catalog explicit reference settings; they are not a fresh accuracy replication.')
    write_json(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,required=True);a=p.parse_args();r=run(a.catalog)
    print(json.dumps(dict(models=len(r['C_statistics'])//3,figures=len(r['figures']),new_training=False,actual_process_seconds=r['actual_process_seconds'])))
