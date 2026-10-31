"""Descriptive, same-image choice geometry before/after Wang; no fitting."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.observation import make_target,balanced_weights,choice_matrix
from tools.plot_current_human_fit import CLASSES


def jsd(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float);mid=(p+q)/2
    return float(np.mean(np.sum(.5*rel_entr(p,mid)+.5*rel_entr(q,mid),axis=-1))/np.log(2))


def audit(source,human_root,output):
    source,human_root,output=map(Path,(source,human_root,output))
    if output.exists():raise FileExistsError('Preserve diagnostic revisions')
    a=read(source);bank=read(a['source_bank']);task=a['task'];k=int(task[0])
    if a['schema']!='causal_native_transfer_audit_v2' or sha(a['source_bank'])!=a['source_bank_sha256']:
        raise ValueError('Bound transfer audit required')
    if bank['cohort_sha256']!=sha(human_root/'cohort.json'):raise ValueError('Human cohort changed')
    keys={(r['source_id'],r['noise_level']) for r in a['records']};human=[r for r in load_rows(human_root,task) if (r['source_id'],r['noise_level']) in keys]
    if len({r['subject_id'] for r in human})!=20 or len(human)!=20*len(keys):raise ValueError('Same20 people and matched stimuli required')
    target=make_target(human,k);models={}
    fields=dict(input_integral='input_choice',end_rate_leader='end_of_input_rate_leader',legacy_decision='legacy_choice')
    for model,spec in a['models'].items():
        rows=[r for r in a['records'] if r['model']==model];stages={}
        for stage,field in fields.items():
            categorical=[dict(source_id=r['source_id'],noise_level=r['noise_level'],label=r['label'],choice=r[field],
                tie=bool(r.get('legacy_tie')) if stage=='legacy_decision' else False) for r in rows]
            groups,matrix=choice_matrix(categorical,k,False,balanced_weights(categorical,False))
            if groups!=target.groups:raise ValueError('Choice conditions misaligned')
            stages[stage]=dict(choice_jsd=jsd(target.matrix,matrix),response_frequencies=matrix.mean(axis=0).tolist(),
                condition_response_matrix=matrix.tolist())
        models[model]=dict(evidence_case=spec['evidence_case'],stages=stages)
    result=dict(schema='pooled_choice_transfer_diagnostic_v1',task=task,status='diagnostic',source=str(source.resolve()),source_sha256=sha(source),
        human_cohort_sha256=sha(human_root/'cohort.json'),human_trials_sha256=sha(human_root/'trials.csv'),code_sha256=sha(__file__),
        n_images=len(keys),human_trials=len(human),human_response_frequencies=target.matrix.mean(axis=0).tolist(),models=models,
        conditions=target.groups,new_neural_trials=0,parameters_fitted=False,selection_performed=False,goal_complete=False,
        interpretation='Pooled same-image diagnostic. These divergences are not nested held-out fit scores or acceptance tests. An input rank/rate leader is not a biological decision; unresolved diagnostic ranks are kept in the no-choice column. No times/confidence fabricated.')
    output.mkdir(parents=True);write(output/'comparison.json',result);figure(result,output);return result


def figure(r,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,len(r['models']),figsize=(13,5.4),sharey=True,squeeze=False)
    fig.subplots_adjust(left=.15,right=.99,bottom=.30,top=.82,wspace=.12)
    labels=list(CLASSES[r['task']])+['Tie','None'];colors=['#1976a3','#c36b21','#9f4d8a','#4f9962'][:len(labels)-2]+['#999','#333']
    for ax,(name,spec) in zip(axes[0],r['models'].items()):
        arrays=[r['human_response_frequencies']]+[s['response_frequencies'] for s in spec['stages'].values()]
        left=np.zeros(4)
        for i,(label,color) in enumerate(zip(labels,colors)):
            values=np.array(arrays)[:,i];ax.barh(np.arange(4),values,left=left,color=color,label=label);left+=values
        ax.set(yticks=range(4),yticklabels=['Human','Evidence rank','Wang rate leader','Wang decision'],xlim=(0,1),xlabel='Balanced response fraction',title=name)
        ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,.11),ncol=len(labels))
    fig.suptitle(r['task']+' | where response bias appears | same-image diagnostic')
    fig.supxlabel(f"{r['n_images']} noisy images;20 people; frozen connectors and full Wang. Evidence/rate rank is not a decision.\nDescriptive pooled frequencies, not nested fit scores; no new simulation, fitting or model selection.",fontsize=9)
    for ext in ('png','svg'):fig.savefig(output/('response_bias_transfer.'+ext),dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();r=audit(args.source,args.human_root,args.output)
    print(json.dumps(dict(task=r['task'],choice_jsd={m:{s:v['choice_jsd'] for s,v in x['stages'].items()} for m,x in r['models'].items()},goal_complete=False)))
