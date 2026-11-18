"""Display existing independently reviewed R1 native circuit pairs; no fitting."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.plot_filtered_intrinsic_r3 import human_cells, verified_replay
from tools.plot_filtered_native_progress import checked, close, pin, require


def collect(prepared, bank_path, independent_review):
    sources = {}
    bank = checked(pin(bank_path), sources)
    verified_replay(bank)
    review = checked(pin(independent_review), sources)
    require(review['status'] == 'passed', 'Independent review must have passed')
    require(review['verified_bank']['sha256'] == pin(bank_path)['sha256'], 'Review belongs to another bank')
    task = bank['source_identity']['task']
    target = checked(prepared['tasks'][task]['target'], sources)
    clock = checked(prepared['tasks'][task]['reference_lock'], sources)
    require(clock['DT_slope'] == 1 and not clock['fitted_DT_regression'], 'Fixed additive DT required')
    human, delta = human_cells(target, sources)
    arms = []
    for record, independent in zip(bank['records'], review['scientific']['records'], strict=True):
        require(record['repeat_ids'] == [0] and record['native_controls_eligible'], 'Verified actual R1 required')
        rows = checked(record['endpoints'], sources)
        require(len(rows) == target['images'] and {(r['repeat'],r['index']) for r in rows}
                == {(0,i) for i in range(target['images'])}, 'Full unique native R1 coverage required')
        grouped = defaultdict(list)
        for row in rows:
            require(target['image_metadata'][str(row['index'])] == [row['source_id'],row['noise_level'],row['label']], 'Native condition alignment differs')
            grouped[row['noise_level'],row['label']].append(row)
        cells = []
        for cell in target['cells']:
            part = grouped[cell['noise_level'],cell['label']]
            valid = [r for r in part if r['choice'] >= 0]
            require(len(part) == 36 and valid, 'All 36 images and measurable decisions required')
            cells.append(dict(noise_level=cell['noise_level'], label=cell['label'],
                accuracy=fmean(r['choice']==cell['label'] for r in part),
                DT=fmean(r['L_s']+clock['DT_offset_s'] for r in valid),
                tie_count=sum(r['tie'] for r in part),timeout_count=sum(r['timeout'] for r in part)))
        acc = fmean(abs(c['accuracy']-h['choice'][h['label']]) for c,h in zip(cells,target['cells'],strict=True))
        dt = fmean(abs(c['DT']-h['DT']) for c,h in zip(cells,target['cells'],strict=True))
        J = max(acc/target['margins']['accuracy'],dt/target['margins']['DT'])
        for value,saved in [(acc,independent['metrics']['accuracy_mae']), (dt,independent['metrics']['DT_mean_mae_s']), (J,independent['J'])]:
            delta=max(delta,close(value,saved,'Independent native score differs'))
        arms.append(dict(id=record['id'],parameters=record['intrinsic_parameters'],cells=cells,J=J,accuracy_MAE=acc,DT_MAE_s=dt))
    return dict(task=task,classes=target['classes'],noise_levels=target['noise_levels'],images=target['images'],
        human_rows=target['observations'],human=human,native=arms,DT_offset_s=clock['DT_offset_s'],
        margins=target['margins'],maximum_reconstruction_error=delta,sources=list(sources.values()),
        actual_repeats=1,model_SEM=None,accepted=False)


def draw_panels(axes,data,pooled,legend=False):
    k=len(data['classes']); xs=[100*n for n in data['noise_levels']]
    styles=[('Human', '#182a3b','o','-'),('Reference circuit · R1','#929ba6','^','--'),('Tested circuit · R1','#008b91','s','--')]
    handles=[]
    for row in range(1 if pooled else k):
        for col,endpoint in enumerate(('accuracy','DT')):
            ax=axes[row,col]; factor=100 if endpoint=='accuracy' else 1
            for arm,(label,color,marker,line) in enumerate(styles):
                cells=data['human'] if arm==0 else data['native'][arm-1]['cells']
                means=[]; errors=[]
                for noise in data['noise_levels']:
                    part=[c for c in cells if c['noise_level']==noise and (pooled or c['label']==row)]
                    if arm==0:
                        means.append(fmean(c[endpoint]['mean'] for c in part))
                        people=[fmean(v) for v in zip(*(c[endpoint]['person_means'] for c in part),strict=True)]
                        errors.append(stdev(people)/math.sqrt(len(people)))
                    else:means.append(fmean(c[endpoint] for c in part))
                if arm==0:
                    h=ax.errorbar(xs,[factor*v for v in means],yerr=[factor*v for v in errors],color=color,marker=marker,linestyle=line,capsize=3,linewidth=1.8,label=label)
                else:h,=ax.plot(xs,[factor*v for v in means],color=color,marker=marker,linestyle=line,linewidth=1.8,label=label)
                if row==col==0:handles.append(h)
            ax.set_title(('Pooled' if pooled else data['classes'][row].capitalize())+' · '+('choice accuracy' if col==0 else 'mean DT'))
            ax.set_ylabel('Correct choices (%)' if col==0 else 'Decision time (s)');ax.set_xlabel('Gray-pixel noise (%)');ax.set_xticks(xs)
            ax.grid(alpha=.25);ax.spines[['top','right']].set_visible(False)
            ax.set_ylim((0,104) if col==0 else (0,1.2))
            if col==0:ax.axhline(100/k,color='#b4bbc4',linestyle=':',linewidth=1)
    return handles


def render(all_data,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(13,9),squeeze=False)
    fig.subplots_adjust(top=.74,bottom=.14,hspace=.48,wspace=.23)
    fig.suptitle('Latest reviewed native Wang circuit tests',fontsize=20,fontweight='bold',y=.975)
    fig.text(.5,.925,'Fixed inputs and decision rule · all noisy images · no fitted choice decoder',ha='center')
    for index,data in enumerate(all_data):
        handles=draw_panels(axes[index:index+1],data,True)
        axes[index,0].set_title(f"{len(data['classes'])}-choice · pooled accuracy")
        axes[index,1].set_title(f"{len(data['classes'])}-choice · pooled mean DT")
        left,right=data['native']
        y=.884 if index==0 else .855
        fig.text(.5,y,f"{len(data['classes'])}-choice: accuracy MAE {100*left['accuracy_MAE']:.2f} → {100*right['accuracy_MAE']:.2f} pp; DT MAE {1000*left['DT_MAE_s']:.2f} → {1000*right['DT_MAE_s']:.2f} ms",ha='center',fontsize=10)
    fig.legend(handles,['Human mean ± SEM','Reference circuit · R1','Tested circuit · R1'],loc='upper center',bbox_to_anchor=(.5,.828),ncol=3,frameon=False)
    fig.text(.09,.065,'Human bars: between-person SEM (20 people). Native curves: one actual repeat, no repeat SEM.',fontsize=9)
    fig.text(.09,.035,'Selected DT3+C1 data; fixed additive DT offsets. Exploratory tests, neither task accepted. R3 results are separate.',fontsize=9,color='#91491d')
    fig.savefig(output/'latest_native_pairs_pooled.png',dpi=170,facecolor='white');plt.close(fig)
    for data in all_data:
        k=len(data['classes']);fig,axes=plt.subplots(k,2,figsize=(12,3.1*k+2),squeeze=False,sharex=True)
        fig.subplots_adjust(top=.83,bottom=.10,hspace=.46,wspace=.24)
        fig.suptitle(f'{k}-choice | latest reviewed circuit test by class',fontsize=19,fontweight='bold',y=.97)
        fig.text(.5,.935,f"{data['images']} images · {data['human_rows']:,} retained choice/DT observations · 20 people",ha='center')
        handles=draw_panels(axes,data,False)
        fig.legend(handles,['Human mean ± SEM','Reference circuit · R1','Tested circuit · R1'],loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
        fig.text(.08,.05,'Human SEM only; native R1 has no neural-repeat SEM. Raw circuit decisions; ties/timeouts remain errors.',fontsize=9)
        fig.text(.08,.027,f"DT = neural latency + fixed {1000*data['DT_offset_s']:.2f} ms. Not an accepted final fit; no new fitting or selection.",fontsize=9,color='#91491d')
        fig.savefig(output/f"{data['task']}_latest_native_pair_by_class.png",dpi=170,facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--reviews',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),'Preserve existing plots; choose a fresh output')
    prepared=checked(pin(a.prepared),{});data=[]
    for folder,task,review in [('K3j2','3class','actual_K3_jointLP02_exploratory_intrinsic_R1_01_review.json'),('W0j2','4class','actual_W0_jointLP02_intrinsic_R1_01_review.json')]:
        data.append(collect(prepared,a.root/folder/task/'intrinsic_native_review_01/verified_bank.json',a.reviews/review))
    a.output.mkdir();render(data,a.output)
    manifest=dict(schema='latest_independently_reviewed_native_R1_figures_v1',code=pin(__file__),prepared=pin(a.prepared),tasks=data,files=[pin(f) for f in a.output.glob('*.png')],new_fits=0,new_simulations=0,accepted=False)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=manifest['files'],maximum_reconstruction_error=max(d['maximum_reconstruction_error'] for d in data))))


if __name__=='__main__':main()
