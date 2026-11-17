"""Display existing native Wang R3 measurements; no simulation or fitting."""
from pathlib import Path
from itertools import product
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work')
OUT = Path(__file__).resolve().parent
ROOT = BASE / 'continuous_wang_20261116_v50'
SOURCES = []

def read(path, sha=None):
    path = Path(path)
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if sha is not None and actual != sha:
        raise ValueError(f'Artifact changed: {path}')
    SOURCES.append(dict(path=str(path), sha256=actual))
    return json.loads(payload)

curves = read(ROOT / 'hosted_v3_curves_01/report.json')
registration = read(BASE / 'final_wang_full_corpus_20261116/additive_DT_C_registration_02.json')
TASKS = {
    '3class': ('t11', 'ac684518e588c8999d6b2007b7f896d85c909e24cdfed549aebdf639578cd262'),
    '4class': ('W0', '99cb87fa546009491aa77fcb67081a4ecf7fa28f3042eee60a5abb2008ea1aa9'),
}
NOISE = np.array([.68, .74, .80, .86, .92])
COLORS = {'human': '#182338', 'reference': '#9098a7', 'candidate': '#086bb5'}
CAPTIONS = {'human': 'Human', 'reference': 'Wang reference', 'candidate': 'Wang: measured circuit settings'}
SELECTION = 'Retrospective display: minimum native accuracy MAE among complete control-eligible R3, with fixed-offset DT within its recorded margin. Confidence is excluded from this display ranking.'

def points(score, arm, side, k):
    by_key = {(r['label'], r['noise_level']): r for r in score['arms'][arm]['conditions']}
    if len(by_key) != k * len(NOISE):
        raise ValueError('Incomplete class/noise conditions')
    return np.array([[[100*by_key[c, float(n)][side+'_accuracy'],
                       1000*by_key[c, float(n)][side]['DT']] for n in NOISE] for c in range(k)])

def prepare(task, name, identity):
    review = read(ROOT / f'hosted_review_v3_01/{task}/review.json')
    if not review['whole_version_preserved']:
        raise ValueError('Unpreserved snapshot')
    pool = [s for s in review['measured_reports'] if s['status']=='scored'
            and s.get('actual_native_objective') and s.get('complete_coverage')
            and s.get('native_controls_eligible') and s['repeat_ids']==[0,1,2]
            and s['arms']['candidate']['metrics']['DT_mean_mae_s'] <= s['margins']['DT']]
    score = min(pool, key=lambda s: s['arms']['candidate']['metrics']['accuracy_mae'])
    inv = read(review['inventory']['path'], review['inventory']['sha256'])
    files = {f['name']: f for f in inv['files']}
    labels = curves['tasks'][task]['classes']
    k = len(labels)
    offset = registration['tasks'][task]['DT']['offset_s']
    rows = []
    for repeat in range(3):
        f = files[f'wang_fit/native/trials/{identity}/repeat-{repeat:02d}/complete.json']
        proof = read(f['local_path'], f['sha256'])
        if proof['identity'] != identity or proof['repeat'] != repeat or not proof['eligible']:
            raise ValueError('Native identity/repeat/control mismatch')
        if len(proof['rows']) != (540 if k==3 else 720):
            raise ValueError('Incomplete stimulus coverage')
        if len({r['index'] for r in proof['rows']}) != len(proof['rows']):
            raise ValueError('Duplicate stimulus in native repeat')
        rows.append(proof['rows'])
    if any({r['index'] for r in block} != {r['index'] for r in rows[0]} for block in rows):
        raise ValueError('Repeat image sets differ')
    acc = np.empty((3,k,5)); dt_num = np.empty_like(acc); dt_den = np.empty_like(acc)
    for rep, block in enumerate(rows):
        for c in range(k):
            for j,n in enumerate(NOISE):
                cell = [r for r in block if r['label']==c and r['noise_level']==float(n)]
                valid = [r for r in cell if not r['tie'] and not r['timeout'] and r['choice'] in range(k)]
                acc[rep,c,j] = 100*sum(r['choice']==c and not r['tie'] and not r['timeout'] for r in cell)/len(cell)
                dt_num[rep,c,j] = sum(1000*(r['L_s']+offset) for r in valid)
                dt_den[rep,c,j] = len(valid)
    measured = np.stack([acc.mean(0), dt_num.sum(0)/dt_den.sum(0)], axis=-1)
    candidate = points(score,'candidate','model',k)
    np.testing.assert_allclose(measured, candidate, atol=1e-8, rtol=0)
    samples=[]
    for ids in product(range(3), repeat=3):
        ix=list(ids)
        samples.append(np.stack([acc[ix].mean(0),dt_num[ix].sum(0)/dt_den[ix].sum(0)],axis=-1))
    samples=np.array(samples)
    data={}
    for arm, report_arm, side in [('human','reference','human'),('reference','reference','model')]:
        p=points(score,report_arm,side,k)
        saved=curves['tasks'][task]['curves'][arm]['by_class']
        np.testing.assert_allclose(np.asarray(saved['mean'])[...,:2]*np.array([1,1000]),p,atol=1e-8,rtol=0)
        data[arm]=dict(mean=p.tolist(),lower=(np.array(saved['lower95'])[...,:2]*[1,1000]).tolist(),
                       upper=(np.array(saved['upper95'])[...,:2]*[1,1000]).tolist())
    data['candidate']=dict(mean=candidate.tolist(),lower=np.quantile(samples,.025,axis=0).tolist(),
                           upper=np.quantile(samples,.975,axis=0).tolist())
    return dict(task=task,name=name,identity=identity,classes=labels,images=len(rows[0]),
                native_repeats=[0,1,2],parameters=score['parameters'],DT_offset_s=offset,
                raw_choice=True,DT_regression=False,probability_decoder=False,
                reference_metrics=score['arms']['reference']['metrics'],
                candidate_metrics=score['arms']['candidate']['metrics'],
                matched_choice_guards=score['matched_reference_choice_guards'],
                accepted=score['pooled_fit_accepted'],curves=data,
                pooled_candidate=dict(mean=candidate.mean(0).tolist(),
                    lower=np.quantile(samples.mean(1),.025,axis=0).tolist(),
                    upper=np.quantile(samples.mean(1),.975,axis=0).tolist()))

def draw_panel(ax, data, metric):
    for arm in ['human','reference','candidate']:
        d=data[arm]; y=np.asarray(d['mean'])[:,metric]
        lo=np.asarray(d['lower'])[:,metric]; hi=np.asarray(d['upper'])[:,metric]
        ax.fill_between(NOISE*100,lo,hi,color=COLORS[arm],alpha=.12,linewidth=0)
        ax.plot(NOISE*100,y,color=COLORS[arm],ls='--' if arm=='reference' else '-',
                marker='s' if arm=='reference' else 'o',ms=4,lw=1.9,label=CAPTIONS[arm])
    ax.set_xticks(NOISE*100)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
    ax.set_ylim((0,103) if metric==0 else (380,920))
    ax.set_xlabel('Image noise (%)')

def plot_task(r):
    k=len(r['classes']); fig,axes=plt.subplots(2,k,figsize=(3.6*k+.5,7.1),sharex=True,sharey='row')
    for c,label in enumerate(r['classes']):
        d={a:{field:np.asarray(v[field])[c] for field in ('mean','lower','upper')} for a,v in r['curves'].items()}
        for metric in range(2): draw_panel(axes[metric,c],d,metric)
        axes[0,c].set_title(label.capitalize(),loc='left',fontweight='bold')
    axes[0,0].set_ylabel('Native choice accuracy (%)'); axes[1,0].set_ylabel('Mean DT (ms)')
    m=r['candidate_metrics']
    fig.suptitle(f"{r['name']} | native Wang output | all {r['images']} images",fontsize=18,fontweight='bold',y=.98)
    fig.text(.08,.902,f"Accuracy MAE {100*m['accuracy_mae']:.2f} pp | DT MAE {1000*m['DT_mean_mae_s']:.2f} ms | 3 actual native repeats",fontsize=10)
    fig.text(.08,.862,'Archived 2000-neuron / 1000 ms model; fixed 20 Hz + 50 ms dwell decision rule',fontsize=9,color='#475569')
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.51,.055),ncol=3,frameon=False,fontsize=9)
    fig.text(.08,.015,'Choices are direct circuit winners. DT = neural latency + previously locked offset. No choice decoder or DT regression.\n'
             'Shading: 95% resampling intervals; neural intervals use only 3 repeat blocks. Retrospective full-data display; not accepted.',fontsize=8,color='#475569')
    fig.subplots_adjust(top=.80,bottom=.20,left=.08,right=.98,hspace=.20,wspace=.16)
    path=OUT/f"{r['name']}_best_native_by_class.png";fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)
    return str(path)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
results=[prepare(task,*args) for task,args in TASKS.items()]
images=[plot_task(r) for r in results]
report=dict(schema='native_accuracy_dt_display_v1',selection=SELECTION,new_simulations=0,new_fits=0,
            neural_protocol=dict(total_neurons=2000,stimulus_ms=1000,threshold_hz=20,dwell_ms=50),
            scope='all original presented noisy stimuli; descriptive full-data comparison',
            uncertainty='Human participant/source bootstrap from sealed plot; native repeated-block resampling, 3 measured repetitions',
            results=results,sources=SOURCES,images=images)
(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
for r in results:
    print(json.dumps(dict(task=r['task'],identity=r['identity'],accuracy_pp=100*r['candidate_metrics']['accuracy_mae'],
         DT_ms=1000*r['candidate_metrics']['DT_mean_mae_s'],accepted=r['accepted'])))
for path in images: print(path)
