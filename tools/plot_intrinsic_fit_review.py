"""Scientific plots of verified circuit-search CV and descriptive pooled fits."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from vision.config import TASKS


def plot(round_id,part,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    if output.exists():raise FileExistsError('Keep each fit review immutable')
    output.mkdir(parents=True);inputs={}
    data={}
    for task in ('3class','4class'):
        root=ROOT.parent/'work/iterative_human_fit'/round_id/'cpu'/task/part
        result=root/'result.json';pooled=root/'pooled_refit.json'
        data[task]=(read(result),read(pooled))
        for p in (result,pooled):inputs[str(p.resolve())]=sha(p)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    measures=[('choice_jsd','Choice discrepancy'),('time_quantile','Time discrepancy'),('confidence_quantile','Confidence discrepancy')]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,(task,(r,p)) in enumerate(data.items()):
        names=['Original circuit','Selected circuit','Image-free null']
        cases=[r['original'],r['selected'],r['noise_only_null']]
        for col,(key,title) in enumerate(measures):
            ax=axes[row,col];values=[c['aggregate'][key] if c else np.nan for c in cases]
            ax.bar(np.arange(3),values,color=['#8997a1','#20849b','#b59a72'],width=.65)
            for i,value in enumerate(values):
                if np.isfinite(value):ax.text(i,value+.012,f'{value:.3f}',ha='center',fontsize=9)
            bound=r['registered_human_bounds'][key];ax.axhline(bound,color='#aa3349',ls='--',label=f'Human 95% bound: {bound:.3f}')
            ax.set(xticks=np.arange(3),xticklabels=names,title=f'{task}: {title}',ylim=(0,max(*[v for v in values if np.isfinite(v)],bound)*1.22+.03))
            ax.tick_params(axis='x',labelsize=8);ax.legend(loc='upper left',fontsize=8)
    fig.suptitle('Intrinsic Wang search: internal source + subject CV\nLower discrepancy is better; search subset only',fontsize=14)
    fig.savefig(output/'cv_components.png');plt.close(fig)
    metrics=[('accuracy','Accuracy',1.),('DT','Reported DT (s)',None),('RT','Reported RT (s)',None),('C','Confidence',100.)]
    for task,(r,p) in data.items():
        if p['status']!='converged':continue
        rows=p['diagnostics']['conditions'];fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        colors=plt.get_cmap('tab10').colors
        for ax,(key,label,limit) in zip(axes.flat,metrics):
            for cls,name in enumerate(TASKS[task].classes):
                selected=sorted([c for c in rows if c['label']==cls],key=lambda c:c['noise_level'])
                x=[c['noise_level'] for c in selected]
                for side,style,marker in (('human','-','o'),('model','--','x')):
                    y=[np.nan if c[side][key] is None else c[side][key] for c in selected]
                    ax.plot(x,y,ls=style,marker=marker,color=colors[cls],label=f'{name}: {side}',lw=1.8)
            ax.set(xlabel='Gray-pixel noise fraction',ylabel=label,xticks=[.68,.74,.8,.86,.92]);ax.grid(alpha=.15)
            if limit:ax.set_ylim(0,limit*1.06)
        axes[0,0].legend(ncol=2,fontsize=8)
        fig.suptitle(f"{task} | {r['selected']['setting']['id']} | descriptive pooled observation refit\n20 subjects; covered images only; solid human / dashed model; not independent validation",fontsize=12)
        fig.savefig(output/(task+'_conditions.png'));plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        images=[i for i in p['diagnostics']['images'] if i['model']['unique']]
        for ax,key,label in ((axes[0],'C','Confidence'),(axes[1],'accuracy','Image accuracy')):
            for cls,name in enumerate(TASKS[task].classes):
                group=[i for i in images if i['label']==cls]
                ax.scatter([i['human'][key] for i in group],[i['model'][key] for i in group],s=16,alpha=.5,label=name)
            upper=100 if key=='C' else 1;ax.plot([0,upper],[0,upper],color='#999999',ls=':',lw=1)
            relation=p['diagnostics']['relationships'][key];rho=relation['rho']
            ax.set(xlabel='Human '+label,ylabel='Model '+label,xlim=(0,upper),ylim=(0,upper),title='Rank correlation: '+('not estimable' if rho is None else f'{rho:.3f}'))
        axes[0].legend(fontsize=8);fig.suptitle(task+': image-specific agreement (unique model decisions only)')
        fig.savefig(output/(task+'_image_agreement.png'));plt.close(fig)
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()}
    report=dict(schema='intrinsic_fit_review_v1',round_id=round_id,part=part,inputs=inputs,files=files,goal_complete=False,
        caution='CV bars are search-subset internal validation. Condition/image plots are descriptive pooled refits; no neural repeats or independent final test implied.')
    write(output/'figures.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--part',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=plot(a.round_id,a.part,a.output);print(json.dumps(dict(figures=len(r['files']),output=str(a.output.resolve()))))
