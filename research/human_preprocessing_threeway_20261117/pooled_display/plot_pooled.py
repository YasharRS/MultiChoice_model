"""Display sealed preprocessing results only; no refitting or resampling."""
from pathlib import Path
import argparse
import hashlib
import json
import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def pin(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--report',type=Path,required=True)
    cli.add_argument('--review',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Preserve existing displays;use a fresh output')
    report=json.loads(args.report.read_bytes());review=json.loads(args.review.read_bytes())
    if review['status']!='passed' or review['report_sha256']!=pin(args.report)['sha256']:
        raise ValueError('Require independently verified sealed comparison')
    colors=dict(raw='#26364b',roshan='#d97b19',whole='#8a4fa8',native='#008d91')
    fig,axes=plt.subplots(2,4,figsize=(15,7.6))
    x=np.array([68,74,80,86,92])
    metric=[('accuracy','accuracy_percent',100,'Choice accuracy (%)',(0,100)),
            ('DT','DT_ms',1000,'Mean decision time (ms)',None),
            ('RT',None,1000,'Mean human RT (ms)',None),
            ('C','C',1,'Mean confidence (0-100)',(0,100))]
    points={}
    for row,task in enumerate(('3class','4class')):
        t=report['tasks'][task];branches=t['branches'];points[task]={}
        for col,(field,native_field,scale,title,limits) in enumerate(metric):
            ax=axes[row,col];points[task][field]={}
            for branch,key,ls,marker in [('invalid_C_only','raw','-','o'),
                    ('roshan_variance_C_only','roshan',':','^'),
                    ('any_endpoint_whole_trial','whole','--','s')]:
                y=np.asarray(branches[branch]['human'][field]).mean(0)*scale
                points[task][field][branch]=y.tolist()
                # C-only variance screening leaves the other endpoints identical.
                if branch=='roshan_variance_C_only' and field!='C':
                    continue
                ax.plot(x,y,color=colors[key],ls=ls,marker=marker,ms=4,lw=1.8)
            if native_field:
                y=np.asarray(branches['raw']['model']['candidate'][native_field]).mean(0)
                points[task][field]['native_full']=y.tolist()
                ax.plot(x,y,color=colors['native'],marker='D',ms=4,lw=2)
                if field=='C':
                    y=np.asarray(branches['roshan_variance_C_only']['model']['candidate'][native_field]).mean(0)
                    points[task][field]['native_Roshan_mask']=y.tolist()
                    ax.plot(x,y,color=colors['roshan'],ls=':',marker='^',mfc='white',ms=5,lw=1.8)
            else:
                ax.text(.04,.93,'No frozen model RT prediction',transform=ax.transAxes,
                        va='top',fontsize=8.5,color='#596579')
            ax.set_title(title,fontsize=11)
            if limits:ax.set_ylim(limits)
            ax.set_xticks(x);ax.grid(alpha=.18)
            ax.spines[['top','right']].set_visible(False)
            if row==1:ax.set_xlabel('Gray-pixel noise (%)')
            if col==0:ax.set_ylabel(f"{t['name']} | {len(t['classes'])} choices",fontsize=12)
    handles=[Line2D([],[],color=colors['raw'],marker='o',label='Human: invalid-C-only = raw'),
             Line2D([],[],color=colors['roshan'],marker='^',ls=':',label='Human: Roshan screen (C only)'),
             Line2D([],[],color=colors['whole'],marker='s',ls='--',label='Human: any-endpoint whole-trial removal'),
             Line2D([],[],color=colors['native'],marker='D',label='Frozen native candidate: full corpus'),
             Line2D([],[],color=colors['roshan'],marker='^',mfc='white',ls=':',label='Frozen native candidate: Roshan C mask')]
    fig.suptitle('The same Wang model under three human-data preprocessing policies',fontsize=17,y=.98)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,frameon=False,fontsize=9)
    fig.text(.065,.055,'Point estimates only; no new fit or simulation. Roshan masks C on 122/540 and 162/720 images; other endpoints keep full image support.',fontsize=9)
    fig.text(.065,.028,'Whole-trial removal: 20/10,800 and 111/14,400 trials. Wrong choices and legal confidence extremes are retained. Neither model is fully accepted.',fontsize=9)
    fig.subplots_adjust(left=.065,right=.985,top=.79,bottom=.14,hspace=.32,wspace=.25)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=150,facecolor='white');plt.close(fig)
    receipt=dict(schema='threeway_pooled_display_only_v1',report=pin(args.report),review=pin(args.review),
        code=pin(Path(__file__)),figure=pin(args.output),points=points,new_model_fits=0,new_masks=0,
        new_resampling=0,uncertainty='Point estimates only;by-class confidence intervals remain in original study plot')
    with args.output.with_suffix('.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n')
    print(args.output.resolve())


if __name__=='__main__':main()
