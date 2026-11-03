"""Display every measured control, without choosing or promoting a model."""
import os
os.environ['MPLBACKEND']='Agg'
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json


def plot(report,output):
    cpu,start=time.process_time(),time.monotonic()
    report,output=Path(report).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every diagnostic figure')
    value=read(report)
    if value['status'] != 'scalar_and_vector_replayed' or len(value['cases']) != 12:
        raise ValueError('Complete replayed diagnostic first')
    output.mkdir(parents=True)
    fig,(ax,guard)=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.15,1.]})
    base=value['original_H_native_metrics']
    for i,case in enumerate(value['cases']):
        fixed=case['point']['point_type']=='exact_native_input'
        data=case['raw_choice_metrics'];point=case['point']
        label='Fixed native input' if i==8 else 'Free initial input' if i==0 else None
        ax.scatter(data['choice_jsd'],100*data['accuracy_mae'],s=65,marker='s' if fixed else 'o',
                   c='#c23978' if fixed else '#3476b3',label=label,edgecolors='white',zorder=3)
        text='B'+str(point['setting']['bound']) if fixed else 'S'+str(i)
        offset=(5,-12) if i in (2,8,10) else (5,5)
        ax.annotate(text,(data['choice_jsd'],100*data['accuracy_mae']),xytext=offset,textcoords='offset points',fontsize=8)
    ax.scatter(base['choice_jsd'],100*base['accuracy_mae'],c='black',marker='*',s=210,label='Actual full Wang (H)',zorder=5)
    ax.axhline(100*base['accuracy_mae'],c='black',ls=':',lw=.8,alpha=.5)
    ax.axvline(base['choice_jsd'],c='black',ls=':',lw=.8,alpha=.5)
    ax.set(xlabel='Choice-distribution error (JSD)',ylabel='Accuracy MAE (percentage points)',
           xlim=(0,.14),ylim=(0,33),title='Raw choice trade-offs: lower is better')
    ax.grid(alpha=.15);ax.legend(loc='upper left',fontsize=8,framealpha=.95)
    names=['choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction']
    matrix=np.array([[not c['original_nonworse_guards'][n] for n in names] for c in value['cases']],dtype=int)
    guard.imshow(matrix,aspect='auto',cmap=ListedColormap(['#c6e4d0','#ecb4b2']),vmin=0,vmax=1)
    guard.set_xticks(range(5),['JSD','Accuracy','Bias','Tie','Timeout'],rotation=30,ha='right')
    guard.set_yticks(range(12),['B'+str(c['point']['setting']['bound']) if c['point']['point_type']=='exact_native_input'
                              else 'S'+str(i) for i,c in enumerate(value['cases'])])
    for i in range(12):
        for j in range(5):
            guard.text(j,i,'worse' if matrix[i,j] else 'pass',ha='center',va='center',fontsize=8)
    guard.set(title='Original nonworse guards vs H-native R3',ylabel='All 12 preregistered counter settings')
    fig.suptitle('K3 / source_0 own-TRAIN diagnostic / 135 images x 3 repeats',fontsize=13)
    fig.text(.5,.025,'Independent counters are not Wang. No observer fits or held scores; unequal tuning is not a final added-value test.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94))
    files=[]
    for suffix in ('png','svg'):
        p=output/('choice_tradeoffs.'+suffix);fig.savefig(p,dpi=190,facecolor='white')
        files.append(dict(path=str(p),sha256=sha(p)))
    plt.close(fig)
    result=dict(schema='bounded_counter_choice_diagnostic_figures_v29',report=dict(path=str(report),sha256=sha(report)),
                files=files,plot_source_sha256=sha(__file__),actual_process_seconds=time.process_time()-cpu,
                wall_seconds=time.monotonic()-start,selected_model=None,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=plot(a.report,a.output);print(json.dumps(dict(figures=len(v['files']))))
