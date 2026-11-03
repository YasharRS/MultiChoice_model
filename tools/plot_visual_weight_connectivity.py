"""Display all channel-to-channel convolution weights, without blank slice selection."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from tools.native_step_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json


def run(report_path):
    cpu,tick=time.process_time(),time.monotonic();report_path=Path(report_path).resolve();out=report_path.parent
    target=out/'all_channel_weight_connectivity_v2.png'
    if target.exists():raise FileExistsError('Keep every verified display')
    report=json.loads(report_path.read_text(encoding='utf8'));verification=json.loads((out/'verification.json').read_text(encoding='utf8'))
    if verification['status']!='verified' or verification['report']!=bind(report_path):raise ValueError('Verified source illustration required')
    catalog=bound(report['catalog']);models=[e for task in ('3class','4class') for e in catalog['entries'] if e['task']==task and (e['current'] or e['kind']=='original')]
    old=json.loads((out/'connectivity_display.json').read_text(encoding='utf8'))
    if old['verification']!=bind(out/'verification.json') or bind(old['data']['path'])!=old['data']:raise ValueError('Verified channel-sum data changed')
    with np.load(old['data']['path'],allow_pickle=False) as archive:arrays={n:archive[n].copy() for n in archive.files}
    for entry in models:
        if bind(entry['checkpoint']['path'])!=entry['checkpoint']:raise ValueError('Frozen source changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tools.plot_visual_model_audit import mosaic
    fig=plt.figure(figsize=(11.5,10.4))
    grid=fig.add_gridspec(5,3,height_ratios=[1,1,1,1,.065],width_ratios=[.9,1,1.25],
        left=.11,right=.97,top=.93,bottom=.13,hspace=.4,wspace=.45)
    axes=np.asarray([[fig.add_subplot(grid[row,col]) for col in range(3)] for row in range(4)])
    limits={l:max(float(arrays[e['id']+'_conv'+str(l)].max()) for e in models) for l in (2,3)};images={}
    for row,entry in enumerate(models):
        for col,layer in enumerate((1,2,3)):
            ax=axes[row,col];data=arrays[entry['id']+'_conv'+str(layer)]
            if layer==1:
                im=ax.imshow(mosaic(data),cmap='viridis',vmin=0,vmax=1);ax.axis('off')
                ax.text(-.04,.5,entry['id'].replace('_current_rstdp_K8',' current R-STDP').replace('_original',' reference'),rotation=90,ha='right',va='center',transform=ax.transAxes,fontsize=9)
            else:
                im=ax.imshow(np.log10(1+data),origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=np.log10(1+limits[layer]))
                ax.set_yticks([0,199,399]);ax.set_ylabel('Output channel',fontsize=8)
                ax.set_xticks([0,1,2,3] if layer==2 else [0,199,399])
                if row==3:ax.set_xlabel('Input channel')
            images[layer]=im
            if row==0:ax.set_title(('Conv1: all eight raw kernel slices','Conv2: all 400 x 4 channel pairs','Conv3: all 400 x 400 channel pairs')[col],fontsize=9)
    for layer in (1,2,3):
        cb=fig.colorbar(images[layer],cax=fig.add_subplot(grid[4,layer-1]),orientation='horizontal')
        cb.set_label('Weight' if layer==1 else 'log10(1 + spatial sum of weights)',fontsize=8);cb.ax.tick_params(labelsize=7)
    fig.suptitle('Stored weights: early layers preserved; full Conv3 connectivity shown',fontsize=13)
    fig.text(.5,.025,'Conv2/3 sum spatial kernel entries only for display. Identical color scales across checkpoints; no model/input normalization.',ha='center',fontsize=8)
    fig.savefig(target,dpi=175);plt.close(fig)
    value=dict(schema='all_channel_convolution_weight_display_v1',status='verified_spatial_sum_display',source_report=bind(report_path),verification=bind(out/'verification.json'),
        figure=bind(target),data=old['data'],source=bind(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_display=bind(out/'connectivity_display.json'),data_reused_without_new_inference=True,
        mathematical_operation='Conv2/3: sum each raw kernel over spatial axes only; plot log10(1+sum) using one fixed scale per layer for all checkpoints.',
        original_model_weights_changed=False,new_training=False,new_forward_pass=False)
    write_json(out/'connectivity_display_v2.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=run(a.report);print(json.dumps(dict(status=r['status'],new_forward_pass=False)))
