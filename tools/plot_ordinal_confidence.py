"""Verified fixed-scale confidence comparison on the ORIGINAL0--100 scale."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import argparse,sys
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind
from tools.kaggle_parallel_vision import write_json


def plot(review,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every confidence figure')
    proof=read(review)
    if proof['status']!='verified' or not proof['noise_only_RPS_and_raw_means_independently_verified']:raise ValueError('Independent complete controls required')
    output.mkdir(parents=True);fig,axes=plt.subplots(1,2,figsize=(11.6,4.8),sharey=True)
    for ax,task in zip(axes,['3class','4class']):
        v=proof['summary'][task];values=[v[n]['C_mean_MAE'] for n in ('numeric','3','5')]+[v['3']['noimage_numeric_C_mean_MAE']]
        bars=ax.bar(range(4),values,color=['#64748b','#0d9488','#d97706','#9ca3af'],width=.65)
        for bar,x in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,x+.25,f'{x:.2f}',ha='center')
        ax.set(title=task[0]+' choices',xticks=range(4),xticklabels=['Numeric M1','3 levels','5 levels','Noise-only'],ylim=(0,16),ylabel='Mean-confidence error (raw0--100 points)')
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Confidence scale pilot | original0--100 mean error remains primary\nFive source-grouped inner folds inside source_0 TRAIN;20people/task',fontsize=13)
    fig.text(.06,.02,'Ordinal raw means use TRAIN-only within-bin representatives. Actual Wang R3/choices/DT/RT unchanged.\nBoth ordinal models improve over numeric M1 here, but the noise-only control remains better. No final observer or whole human-fit acceptance.',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.85));files=[]
    for ext in ('png','pdf','svg'):
        path=output/('confidence_scale_comparison.'+ext);fig.savefig(path,dpi=170);files.append(bind(path))
    plt.close(fig);write_json(output/'manifest.json',dict(schema='reviewed_ordinal_confidence_figure_v30',review=bind(review),files=files,original_scale_preserved=True,human_fit_accepted=False,goal_complete=False));return files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('review','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();print(len(plot(a.review,a.output)))
