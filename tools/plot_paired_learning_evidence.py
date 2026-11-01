"""Render the completed four-case visual-TRAIN comparison, before Wang."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from behavioral.pilot.common import read,write,sha

CASES=('original','physical_initial','sg','class_stdp')
LABELS=('Reference SNN','Fixed channel thresholds','Surrogate gradient','Class-modulated STDP')
COLORS=('#4477AA','#EE9944','#AA66AA','#228866')
NOISE=(.68,.74,.80,.86,.92)
PREFIX=(5,10,15,20,25,30)


def render(analysis,output):
    analysis,output=Path(analysis).resolve(),Path(output).resolve();report=read(analysis/'comparison.json')
    if report['status']!='complete' or set(report['cases'])!=set(CASES) or report['human_fit_accepted']:
        raise ValueError('Completed visual-TRAIN comparison required; not a human-fit figure')
    if output.exists():raise FileExistsError('Preserve every figure version')
    metrics={}
    for case in CASES:
        entry=report['cases'][case];r=read(entry['review'])
        if r['status']!='verified' or sha(entry['review'])!=entry['review_sha256']:
            raise ValueError('Independent case review changed')
        metrics[case]=entry['metrics']
    output.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(13,8.2));a,b,c,d=axes.ravel()
    x=np.arange(4)
    clean=[100*metrics[k]['clean_balanced_accuracy'] for k in CASES]
    noisy=[100*metrics[k]['noisy_balanced_accuracy'] for k in CASES]
    a.bar(x-.18,clean,width=.35,color=COLORS,alpha=.35,label='Clean')
    bars=a.bar(x+.18,noisy,width=.35,color=COLORS,label='Five-noise mean')
    a.bar_label(bars,labels=[f'{v:.1f}' for v in noisy],padding=3,fontsize=9)
    a.set_xticks(x,['Reference','Thresholds','SG','Class-STDP']);a.set_ylim(0,100)
    a.set_ylabel('Balanced accuracy (%)');a.set_title('A  Class-evidence diagnostic');a.legend(frameon=False,fontsize=9)
    for case,label,color in zip(CASES,LABELS,COLORS):
        m=metrics[case]
        b.plot(range(3),np.array(m['noisy_recall'])*100,'o-',label=label,color=color)
        c.plot(np.array(NOISE)*100,[100*m['by_noise'][str(n)]['30']['balanced_accuracy'] for n in NOISE],
            'o-',color=color,label=label)
        d.plot(PREFIX,[100*np.mean([m['by_noise'][str(n)][str(t)]['balanced_accuracy'] for n in NOISE])
            for t in PREFIX],'o-',color=color,label=label)
    b.set_xticks(range(3),['Cow','Dog','Horse']);b.set_ylim(0,100);b.set_ylabel('Mean noisy recall (%)')
    b.set_title('B  Class balance before Wang')
    c.set_xlabel('Gray-pixel fraction (%)');c.set_ylabel('Balanced accuracy (%)');c.set_ylim(0,100)
    c.set_title('C  Noise dependence; all 30 bins')
    d.set_xlabel('Ordered SNN bins (not milliseconds)');d.set_ylabel('Balanced accuracy (%)');d.set_ylim(0,100)
    d.set_xticks(PREFIX);d.set_title('D  Causal temporal prefixes; noisy mean')
    for ax in axes.ravel():
        ax.axhline(100/3,color='#666666',ls=':',lw=1);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Three-choice vision -> spike-evidence connector',fontsize=16,fontweight='bold',y=.985)
    fig.legend(*b.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.948),ncol=4,frameon=False)
    fig.text(.5,.018,'Five source-grouped outer folds; checkpoint-conditioned visual TRAIN CV. '
        'One SNN training seed per arm; uncertainty is not shown.\n'
        'These are pre-Wang evidence scores, not neural choice accuracy or human choice/time/confidence fit.',
        ha='center',fontsize=9,color='#555555')
    fig.tight_layout(rect=(0,.07,1,.90))
    png=output/'paired_learning_evidence.png';svg=output/'paired_learning_evidence.svg'
    fig.savefig(png,dpi=170,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig)
    write(output/'provenance.json',dict(schema='paired_learning_visual_TRAIN_figure_v1',
        analysis_sha256=sha(analysis/'comparison.json'),plotter_sha256=sha(__file__),
        files={p.name:sha(p) for p in (png,svg)},new_fits=0,new_neural_trials=0,
        TEST_or_human_data_used=False,human_fit_accepted=False))
    return png


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('analysis','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(render(a.analysis,a.output))
