"""TRAIN-pilot diagnostics, never a new held human fit or time calibration."""
from pathlib import Path
import hashlib,json,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]/'Multichoice_model';sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.kaggle_parallel_vision import write_json
base=ROOT.parent/'work/pooled_human_fit_20261101'
rp=base/'drive_matched_native_choice_review_01.json';check=base/'drive_matched_native_choice_independent_check_02.json'
d=json.loads(rp.read_text());c=json.loads(check.read_text());assert c['status']=='verified' and c['score_views']==76
def bind(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
assert c['review']==bind(rp)
out=base/'drive_matched_native_figures_01';assert not out.exists();out.mkdir()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#243140','xtick.color':'#354151','ytick.color':'#354151'})
fig,axes=plt.subplots(2,3,figsize=(13,7.5));colors={'human':'#111111','reference':'#7C8592','original_gain':'#0072B2','candidate':'#D55E00','noimage':'#009E73'}
labels={'human':'Human TRAIN','reference':'Visual reference','original_gain':'Same head: original gain','candidate':'Same head: mean-matched gain','noimage':'No-image probabilities'}
aggregates={};handles={}
for row,task in enumerate(('3class','4class')):
    records=sorted([r for r in d['records'] if r['task']==task and r['context'].startswith('source_')],key=lambda r:r['context'])
    assert len(records)==5
    noises=sorted({g[0] for r in records for g in r['candidate']['groups']});series={};neural={}
    for name in ('human','reference','original_gain','candidate'):
        values=[]
        for noise in noises:
            values.append(float(np.mean([r['candidate']['human_matrix'][i][g[1]] if name=='human' else r[name]['model_matrix'][i][g[1]]
                 for r in records for i,g in enumerate(r['candidate']['groups']) if g[0]==noise])))
        series[name]=values
        line,=axes[row,0].plot(np.array(noises)*100,np.array(values)*100,marker='o' if name!='human' else 's',
            color=colors[name],linewidth=1.8 if name=='human' else 1.4,markersize=4,label=labels[name],linestyle='--' if name=='reference' else '-')
        handles[name]=line
    for name,key in [('reference','visual_reference'),('original_gain','original_gain'),('candidate','matched_gain')]:
        values=[]
        for noise in noises:
            vals=[g['mean_neural_L_s'] for r in records for g in r['neural'][key]['groups'] if g['noise']==noise]
            values.append(float(np.mean(vals))*1000 if vals else None)
        neural[name]=values
        axes[row,2].plot(np.array(noises)*100,[np.nan if v is None else v for v in values],color=colors[name],marker='o',
             markersize=4,linewidth=1.4,linestyle='--' if name=='reference' else '-')
    x=np.arange(5)
    for name,offset in [('reference',-.18),('original_gain',-.06),('candidate',.06),('noimage',.18)]:
        values=[r[name]['choice_jsd'] for r in records]
        line,=axes[row,1].plot(x+offset,values,marker='o',markersize=5,color=colors[name],linewidth=.8,alpha=.9,label=labels[name])
        handles.setdefault(name,line)
    k=3 if task=='3class' else 4
    axes[row,0].axhline(100/k,color='#b5bec9',linestyle=':',linewidth=1)
    axes[row,0].set(ylim=(0,100),xlabel='Recorded noise level (%)',ylabel=f'{k} choices\nChoice accuracy (%)',xticks=np.array(noises)*100)
    axes[row,1].set(ylim=(0,.4),xlabel='Original source-fold context (TRAIN)',ylabel='Response JSD (lower is better)',xticks=x,xticklabels=[f'{i+1}' for i in range(5)])
    axes[row,2].set(ylim=(0,800),xlabel='Recorded noise level (%)',ylabel='Neural latency (ms; not human DT/RT)',xticks=np.array(noises)*100)
    for ax in axes[row]:ax.grid(axis='y',color='#e7ebf0',linewidth=.7);ax.set_axisbelow(True)
    summary={name:{m:float(np.mean([r[name][m] for r in records])) for m in ('choice_jsd','accuracy_mae','balanced_accuracy','unique_fraction')}
             for name in ('reference','original_gain','candidate','noimage')}
    aggregates[task]=dict(source_context_average=summary,human_pilot_accuracy=float(np.mean(series['human'])),
        psychometric=dict(noises=noises,curves=series),neural_latency_ms=neural,
        note='Equal mean over five overlapping TRAIN contexts; one actual native path/image, three source images/class/context. No independent-cohort CI.',
        registered_family=d['summary'][task]['registered_family'],pilot_summary=d['summary'][task])
for ax,title in zip(axes[0],['Paired TRAIN psychometric diagnostic','Actual response-distribution error','Decision timing diagnostic']):ax.set_title(title,pad=11)
fig.suptitle('One global input-gain correction: full 2,000-neuron Wang, frozen SNN and bridge',fontsize=13,fontweight='bold',y=.98)
fig.legend([handles[k] for k in ('human','reference','original_gain','candidate','noimage')],
           [labels[k] for k in ('human','reference','original_gain','candidate','noimage')],loc='lower center',bbox_to_anchor=(.5,.047),ncol=5,frameon=False,fontsize=8)
fig.text(.5,.018,'TRAIN-only paired R1 pilot; overlapping image subsets. Neither new gain passes the promotion rule. No new human DT/RT/confidence fit.',ha='center',fontsize=8,color='#465163')
fig.subplots_adjust(left=.065,right=.985,top=.89,bottom=.16,wspace=.3,hspace=.37)
for ext in ('png','svg'):fig.savefig(out/('paired_TRAIN_gain_control.'+ext),dpi=180,facecolor='white')
plt.close(fig)
write_json(out/'summary.json',dict(status='verified_diagnostic_export',created_at=datetime.now(timezone.utc).isoformat(),
    source=bind(__file__),review=bind(rp),independent_check=bind(check),tasks=aggregates,human_fit_accepted=False,goal_complete=False))
write_json(out/'manifest.json',dict(files=[bind(p) for p in sorted(out.iterdir())],new_fits=0,new_native_paths=0,held_human_outcomes_read=False,goal_complete=False))
print(json.dumps(dict(status='exported',figure=str((out/'paired_TRAIN_gain_control.png').resolve()))))
