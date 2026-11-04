"""Reviewed TRAIN localization figures, with no new fitting or model selection."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.protected_kinetic_api import read,bind,BASE
from tools.kaggle_parallel_vision import write_json


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve all figure deliveries')
    proof=read(BASE/'protected_temporal_transfer_review_01.json')
    check=read(BASE/'protected_cached_readout_review_02.json')
    if proof['status']!='verified_diagnostic_not_fit' or check['status']!='verified_TRAIN_sensitivity_not_model_selection':raise ValueError('Independent reviews required')
    d=read(proof['producer']['path']);paths=read(d['path_diagnostics']['path']);s=read(check['producer']['path'])
    colors=dict(reference='#008a8d',N120='#c66c23');fig,axes=plt.subplots(2,2,figsize=(13.4,9.3))
    fig.suptitle('Where does the protected 3-choice model lose the human response pattern?',fontsize=17,y=.99)
    fig.text(.5,.947,'Source0 TRAIN pilot | 27 sources · 135 noisy images · 405 actual paths/model | exact head9506',ha='center',fontsize=11)
    a=axes[0,0]
    for name,rr in paths.items():
        x=np.sort([r['L_s'] for r in rr if r['L_s'] is not None]);a.step(x,np.arange(1,len(x)+1)/len(x)*100,where='post',label='Reference NMDA100' if name=='reference' else 'NMDA120',color=colors[name])
    a.axvline(.3,ls=':',color='gray',label='Earliest allowed decision (.300s)')
    a.set(xlabel='Neural latency from input onset (s)',ylabel='Native paths decided (%)',xlim=(0,1.05),ylim=(0,102),title='A. 71.4% of reference paths decide at the readout floor')
    a.legend(fontsize=8,loc='lower right')
    a=axes[0,1]
    curves=[('uncompressed_c1','normalized_evidence_expected_mass','Raw evidence: expected response mass','#8655a0'),
            ('actual_c025','normalized_evidence_expected_mass','Actual contrast .25: expected mass','#bd8d39'),
            ('actual_c025','integrated_argmax','Integrated evidence: hard winner','#556477')]
    for case,kind,label,color in curves:
        rr=[r for r in d['prefixes'] if r['evidence']==case and r['diagnostic']==kind]
        a.plot([r['prefix'] for r in rr],[r['choice_loss'] for r in rr],marker='o',ms=4,label=label,color=color)
    a.axhline(d['baseline_native_metrics']['reference']['choice_loss'],color=colors['reference'],ls='--',label='Actual reference Wang decisions')
    a.set(xlabel='Included ordered evidence bins',ylabel='Original normalized choice error (lower is better)',xticks=[5,10,15,20,25,30],ylim=(0,5.4),title='B. Later hard winners do not resolve the mismatch')
    a.legend(fontsize=7.8,loc='upper left')
    a=axes[1,0];names=['reference','later_gate','longer_dwell','positive_margin','higher_threshold']
    labels=['Reference','Later gate','Longer dwell','5Hz margin','30Hz threshold'];values=[s['views'][n]['choice_loss'] for n in names]
    a.bar(np.arange(5),values,color=[colors['reference']]+['#a6adb4']*4,width=.65)
    a.set(xticks=np.arange(5),xticklabels=labels,ylabel='Original normalized choice error',ylim=(0,5.3),title='C. Four isolated causal readout probes: none passes all guards')
    a.tick_params(axis='x',labelsize=8)
    for i,v in enumerate(values):a.text(i,v+.08,f'{v:.2f}',ha='center',fontsize=10)
    a=axes[1,1];human=np.asarray(d['human_response_matrix'])[:,:3].mean(0)*100;x=np.arange(3)
    for offset,(name,label,color) in zip([-.25,0,.25],[('human','Human','#243449'),('reference','Reference',colors['reference']),('N120','NMDA120',colors['N120'])]):
        value=human if name=='human' else np.asarray(d['baseline_native_metrics'][name]['response_matrix'])[:,:3].mean(0)*100
        a.bar(x+offset,value,width=.24,label=label,color=color)
    a.set(xticks=x,xticklabels=['Cow','Dog','Horse'],ylabel='Class/noise-balanced response frequency (%)',ylim=(0,50),title='D. Excess cow responses remain on this pilot')
    a.legend(fontsize=8)
    for a in axes.flat:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
    fig.text(.06,.045,'TRAIN-only diagnostics; no held outcomes, new neural paths, observer fits or best-model replacement.',fontsize=9,color='#526172')
    fig.text(.06,.022,'Expected mass is a descriptive CPU control, not a neural trial. No uncertainty bands; neither task is accepted.',fontsize=9,color='#526172')
    fig.tight_layout(rect=[.03,.075,.995,.93],h_pad=2.5,w_pad=2.5)
    output.mkdir(parents=True)
    for ext in ('png','svg'):fig.savefig(output/('protected_transfer_diagnostic.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    result=dict(status='reviewed_TRAIN_diagnostic_figures',source=bind(__file__),temporal_review=bind(BASE/'protected_temporal_transfer_review_01.json'),readout_review=bind(BASE/'protected_cached_readout_review_02.json'),files=[bind(p) for p in sorted(output.iterdir())],new_fits=0,new_neural_paths=0,model_selected=False,goal_complete=False)
    write_json(output/'delivery.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
