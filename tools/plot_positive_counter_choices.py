"""Standalone diagnostic of all fixed-head independent-counter choice controls."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tools.screen_time_scale_choices import bind,bound
from tools.kaggle_parallel_vision import write_json


def plot(report,output):
    tick,cpu=time.monotonic(),time.process_time()
    report,output=Path(report).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous scientific figures')
    data=bound(bind(report));reg=bound(data['registration'])
    choice=bound(reg['choice_registration']);protocol=bound(choice['protocol'])
    fold=next(v for v in protocol['tasks']['3class']['folds']['source'] if v['fold']==0)
    margins=fold['human_human_margins'];native=data['original_positive_native_metrics']
    fig,(ax,table_ax)=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.25,1]})
    fig.suptitle('Qualified K3 input: full Wang versus independent count races',fontsize=14,y=.97)
    ax.add_patch(Rectangle((0,0),margins['choice_jsd'],100*margins['accuracy'],facecolor='#e7f2e4',edgecolor='none'))
    ax.axvline(margins['choice_jsd'],ls='--',c='#6b8766',lw=1)
    ax.axhline(100*margins['accuracy'],ls='--',c='#6b8766',lw=1,label='TRAIN human-human margins')
    labeled=set()
    for case in data['cases']:
        m=case['raw_choice_metrics'];matched=case['sensory_gain_and_contrast_match']
        color,marker=('#2372ae','o') if matched else ('#8c8c8c','^')
        label='Four identical-input bounds' if matched else 'Eight gain/contrast initial points'
        ax.scatter(m['choice_jsd'],100*m['accuracy_mae'],color=color,marker=marker,s=42,
                   label=label if label not in labeled else None,zorder=3)
        labeled.add(label)
        if matched:
            name='B'+str(case['point']['setting']['bound'])
            ax.annotate(name,(m['choice_jsd'],100*m['accuracy_mae']),xytext=(5,5),textcoords='offset points',fontsize=9)
    ax.scatter(native['choice_jsd'],100*native['accuracy_mae'],marker='*',color='#202020',s=160,label='Full Wang, fixed positive head',zorder=5)
    ax.set(xlim=(0,.12),ylim=(0,31),xlabel='Choice Jensen-Shannon divergence',ylabel='Class/noise accuracy error (percentage points)')
    ax.grid(alpha=.15);ax.legend(loc='upper left',fontsize=8,framealpha=.95)
    table_ax.axis('off')
    example=next(c for c in data['cases'] if c['point']['id']=='fixed-input-bound-128')['raw_choice_metrics']
    rows=[('Choice JSD','choice_jsd',1),('Accuracy MAE (pp)','accuracy_mae',100),
          ('Maximum bias (pp)','max_response_bias',100),('Ties (%)','tie_fraction',100),('Timeouts (%)','timeout_fraction',100)]
    values=[[label,f'{native[key]*scale:.3f}',f'{example[key]*scale:.3f}'] for label,key,scale in rows]
    table=table_ax.table(cellText=values,colLabels=['Raw choice discrepancy','Wang','Bound 128'],loc='center',cellLoc='right',colWidths=[.55,.22,.25])
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,2)
    table_ax.set_title('Illustrative matched-input control; no model selected',fontsize=10,pad=18)
    table_ax.text(.02,.14,'Bound 128 lowers JSD and accuracy error,\nbut increases bias and missing decisions.\n0 of 12 settings pass all five nonworse guards.',transform=table_ax.transAxes,fontsize=10,va='top')
    fig.text(.5,.035,'Same 135 images / 20 people / ownTRAIN only; 3 actual repeats per model. No observer fitting or uncertainty intervals.\nCPU and CUDA random draws differ; this does not establish the necessity of Wang recurrence.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.065,right=.97,top=.84,bottom=.21,wspace=.35)
    output.mkdir(parents=True)
    for extension in ('png','svg'):fig.savefig(output/('choice_tradeoffs.'+extension),dpi=180)
    plt.close(fig)
    result=dict(schema='positive_head_counter_choice_figure_v29',report=bind(report),plotter=bind(__file__),
        files=[bind(output/('choice_tradeoffs.'+ext)) for ext in ('png','svg')],
        all12settings_shown=True,no_winner_selected=True,no_uncertainty_estimate_in_figure=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output/'manifest.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(dict(files=len(plot(a.report,a.output)['files']))))
