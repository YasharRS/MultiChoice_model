"""Plot independently verified native predictive performance, not human fit."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from behavioral.pilot.common import read
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def plot(review,output):
    review,output=Path(review),Path(output)
    if output.exists():raise FileExistsError('Preserve figure delivery')
    proof=read(review)
    if proof['status']!='verified':raise ValueError('Independent native review required')
    for c in proof['contexts']:require(c['result'])
    output.mkdir();fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True);data=[]
    for row,task in enumerate(('3class','4class')):
        contexts=[c for c in proof['contexts'] if c['task']==task and c['context'].startswith('source_')]
        axis=axes[row,0];x=np.arange(2);width=.34
        for j,(family,key,color) in enumerate([('Full evidence','baseline_nll','#667a8c'),('Drive + timing','enhanced_nll','#ce7b36')]):
            values=[np.mean([c['gate']['axes'][a][key] for c in contexts]) for a in ('source','stream')]
            axis.bar(x+(j-.5)*width,values,width,label=family,color=color)
            for xx,v in zip(x+(j-.5)*width,values):axis.text(xx,v,f'{v:.3f}',ha='center',va='bottom',fontsize=9)
        ymax=max(c['gate']['axes'][a][key] for c in contexts for a in ('source','stream') for key in ('baseline_nll','enhanced_nll'))
        axis.set_xticks(x,['Held source','Held physical stream']);axis.set_ylim(0,1.3*ymax);axis.set_ylabel('Conditional native-choice NLL (lower is better)')
        axis.set_title(f'{task}: predicting actual frozen Wang responses');axis.legend(fontsize=8)
        axis=axes[row,1]
        for a,offset,color in [('source',-.08,'#367c9e'),('stream',.08,'#9366a2')]:
            values=[100*c['gate']['axes'][a]['relative_gain'] for c in contexts];axis.plot(np.arange(5)+offset,values,'o-',label=a,color=color)
        axis.axhline(5,color='#555555',linestyle='--',label='5% preregistered minimum');axis.axhline(0,color='#aaaaaa',linewidth=.7)
        axis.set_xticks(range(5),[c['context'] for c in contexts],rotation=20);axis.set_ylabel('NLL reduction versus matched baseline (%)');axis.set_title('Both validation axes must qualify');axis.legend(fontsize=8)
        data.extend(dict(task=task,context=c['context'],gate=c['gate'],selected=c['selected']) for c in contexts)
    fig.suptitle('Native response surrogate control — no new human fit or neural simulation',fontsize=13)
    paths=[]
    for ext in ('png','svg'):
        p=output/('native_transfer_prediction_comparison.'+ext);fig.savefig(p,dpi=170);paths.append(binding(p))
    plt.close(fig);write_json(output/'source_context_metrics.json',data);paths.append(binding(output/'source_context_metrics.json'))
    result=dict(schema='native_transfer_figures_v1',independent_review=binding(review),files=paths,human_fit_accepted=False,new_native_paths=0,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=plot(a.review,a.output);print(json.dumps({'files':len(r['files'])}))
