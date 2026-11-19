"""Requested plots of the reviewed raw four-choice result; no model fitting."""
import argparse,collections,csv,hashlib,json,math,os,statistics,sys,time
from datetime import datetime,timezone
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
NOISES=[.68,.74,.80,.86,.92]
CLASSES=['Car','Cow','Cup','Pear']
OFFSET=.40484409904298024


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(p):return json.loads(Path(p).read_bytes())


def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])


def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
        review=checked(reg['native_review'])
        assert review['status']=='passed' and review['repeats']==[0] and review['DATA_paths']==1440 and not review['accepted']
        bank=checked(review['verified_bank']);assert bank['schema']=='shared_W0_CowRest_verified_native_bank_v1'
        target=checked(bank['target']);assert target['classes']==[x.lower() for x in CLASSES]
        dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
        participants=set();seen=set();human=collections.defaultdict(lambda:collections.defaultdict(list))
        with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                index=int(row['vision_sample_index']);person=row['subject_id'];label=int(row['true_label_vision']);noise=round(float(row['noise_level']),2)
                assert row['valid_choice']==row['valid_DT']=='True' and (index,person) not in seen
                assert [row['source_id'],float(row['noise_level']),label]==target['image_metadata'][str(index)]
                choice=int(row['choice_vision']);dt=float(row['decision_time_s'])
                assert choice in range(4) and math.isfinite(dt) and dt>0
                participants.add(person);seen.add((index,person));human[label,noise][person].append((int(choice==label),dt))
        assert len(seen)==14324 and len(participants)==20 and len({i for i,p in seen})==720
        people=sorted(participants)
        native={record['role']:checked(record['endpoints']) for record in bank['records']}
        assert set(native)=={'reference','candidate'}
        for rows in native.values():
            assert len(rows)==720 and {r['index'] for r in rows}==set(range(720)) and {r['repeat'] for r in rows}=={0}
        values={};cells=[]
        for label in range(4):
            for noise in NOISES:
                group=human[label,noise];assert set(group)==participants
                subject=[[statistics.fmean(v[k] for v in group[p]) for k in (0,1)] for p in people]
                mean=[statistics.fmean(v[k] for v in subject) for k in (0,1)]
                sem=[statistics.stdev(v[k] for v in subject)/math.sqrt(20) for k in (0,1)]
                frozen=next(c for c in target['cells'] if c['label']==label and c['noise_level']==noise)
                assert abs(mean[0]-frozen['choice'][label])<1e-12 and abs(mean[1]-frozen['DT'])<1e-12
                models={};counts={}
                for role,rows in native.items():
                    part=[r for r in rows if r['label']==label and r['noise_level']==noise];assert len(part)==36
                    unique=[r for r in part if r['choice']>=0]
                    assert unique and all(not r['tie'] and not r['timeout'] and r['L_s'] is not None for r in unique)
                    models[role]=[sum(r['choice']==label for r in part)/36,statistics.fmean(r['L_s']+OFFSET for r in unique)]
                    counts[role]=dict(images=36,unique_decisions=len(unique),ties=sum(r['tie'] for r in part),timeouts=sum(r['timeout'] for r in part))
                reduction=[abs(models['reference'][k]-mean[k])-abs(models['candidate'][k]-mean[k]) for k in (0,1)]
                cell=dict(label=label,stimulus_class=CLASSES[label],noise_percent=round(100*noise),human_mean=mean,human_SEM=sem,
                    reference=models['reference'],new=models['candidate'],native_counts=counts,
                    accuracy_absolute_error_reduction_pp=100*reduction[0],DT_absolute_error_reduction_ms=1000*reduction[1])
                cells.append(cell);values[label,noise]=dict(subject=subject,models=models)
        metrics={}
        for role in native:
            metrics[role]=dict(accuracy_mae=statistics.fmean(abs(c[role if role=='reference' else 'new'][0]-c['human_mean'][0]) for c in cells),
                DT_mean_mae_s=statistics.fmean(abs(c[role if role=='reference' else 'new'][1]-c['human_mean'][1]) for c in cells))
            for key,value in metrics[role].items():assert abs(value-review['independent_stdlib_scores'][role]['metrics'][key])<1e-12
        pooled=[]
        for noise in NOISES:
            subjects=[[statistics.fmean(values[label,noise]['subject'][p][k] for label in range(4)) for k in (0,1)] for p in range(20)]
            pooled.append(dict(noise_percent=round(noise*100),human_mean=[statistics.fmean(v[k] for v in subjects) for k in (0,1)],
                human_SEM=[statistics.stdev(v[k] for v in subjects)/math.sqrt(20) for k in (0,1)],
                reference=[statistics.fmean(values[label,noise]['models']['reference'][k] for label in range(4)) for k in (0,1)],
                new=[statistics.fmean(values[label,noise]['models']['candidate'][k] for label in range(4)) for k in (0,1)]))
        out=Path(reg['output']);out.mkdir()
        numeric=dict(schema='reviewed_W0_CowRest_raw_native_accuracy_DT_plot_values_v1',native_review=reg['native_review'],
            metric_order=['accuracy_fraction','mean_DT_seconds'],cells=cells,pooled=pooled,verified_objective_metrics=metrics,
            pooling='Equal class means at each noise; human SEM from20participant means using the same equal-class weights.',
            raw_Wang_choices=True,fixed_additive_DT_offset_seconds=OFFSET,DT_slope=1.,
            model_repetitions_per_image=1,neural_SEM_available=False,positive_error_reduction_means_closer_to_human=True)
        put(out/'plot_values.json',numeric)
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
            'axes.titlesize':13,'axes.labelsize':11,'figure.facecolor':'white','savefig.facecolor':'white'})
        colors=dict(human='#223043',reference='#8e98a8',new='#d67616')
        dt_top=math.ceil((max(c['human_mean'][1]+c['human_SEM'][1] for c in cells)+.08)*10)/10
        dt_top=max(dt_top,math.ceil((max(max(c['reference'][1],c['new'][1]) for c in cells)+.04)*10)/10)
        def draw(ax,part,k,title):
            x=[c['noise_percent'] for c in part];scale=100 if k==0 else 1
            ax.plot(x,[c['reference'][k]*scale for c in part],'^--',color=colors['reference'],lw=3.2,markersize=8,label='Reference W0 (raw Wang, R1)',zorder=2)
            ax.plot(x,[c['new'][k]*scale for c in part],'-s',color=colors['new'],lw=2.1,markersize=5.5,markerfacecolor='white',markeredgewidth=1.8,label='New shared connection (raw Wang, R1)',zorder=3)
            ax.errorbar(x,[c['human_mean'][k]*scale for c in part],yerr=[c['human_SEM'][k]*scale for c in part],
                fmt='o-',color=colors['human'],lw=2.1,markersize=5.7,capsize=3.5,elinewidth=1.2,label='Human mean +/- SEM (20 people)',zorder=4)
            ax.set_title(title,loc='left',fontweight='semibold');ax.set_xticks(x);ax.set_xlim(66,94);ax.grid(alpha=.18)
            ax.set_xlabel('Gray-pixel noise (%)');ax.set_ylabel('Correct choices (%)' if k==0 else 'Mean decision time (s)')
            ax.set_ylim(0,100 if k==0 else dt_top)
            if k==0:ax.axhline(25,color='#b8c0ca',ls=':',lw=1.1,zorder=0)
        for byclass,name in [(False,'W0_new_result_pooled'),(True,'W0_new_result_by_class')]:
            nrows=4 if byclass else 1
            fig,axes=plt.subplots(nrows,2,figsize=(13.8,13.2 if byclass else 5.2),squeeze=False)
            for row in range(nrows):
                part=[c for c in cells if c['label']==row] if byclass else pooled
                label=CLASSES[row] if byclass else 'Pooled (equal class weights)'
                for k,metric in enumerate(['Accuracy','Decision time']):draw(axes[row,k],part,k,label+' | '+metric)
            handles,labels=axes[0,0].get_legend_handles_labels();order=[2,0,1]
            fig.legend([handles[j] for j in order],[labels[j] for j in order],loc='upper center',ncol=3,frameon=False,
                bbox_to_anchor=(.5,.964 if byclass else .91),fontsize=9.6)
            fig.suptitle('4-choice task | reviewed new connection versus reference',fontsize=18,y=.996,fontweight='bold')
            if byclass:
                fig.text(.055,.025,'All 720 noisy images | 14,324 filtered trials | 20 participants. Human bars: SEM across participants.\nEach model has one actual repeat/image: no neural SEM. Ties/timeouts remain accuracy errors; DT uses unique decisions.\nRaw Wang choices; DT = neural latency + fixed 0.404844 s. Same-cohort descriptive comparison; neither fit is accepted.',fontsize=9,color='#556273')
                fig.tight_layout(rect=(.015,.075,.995,.935),h_pad=2.1,w_pad=2.0)
            else:
                fig.text(.055,.018,'All 720 noisy images | 14,324 filtered trials | 20 participants. Human bars: SEM; model: one actual repeat/image (R1).\nRaw Wang choices; DT uses the same fixed +0.404844 s offset. No new fitting or simulation. Same-cohort descriptive result.',fontsize=9,color='#556273')
                fig.tight_layout(rect=(.015,.11,.995,.82),w_pad=2.)
            fig.savefig(out/(name+'.png'),dpi=160);fig.savefig(out/(name+'.svg'));plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(13.8,5.0))
        cmap=LinearSegmentedColormap.from_list('closer_or_further',['#b8383f','#fffdf8','#19866a'])
        for ax,key,title,unit,decimals in zip(axes,
                ['accuracy_absolute_error_reduction_pp','DT_absolute_error_reduction_ms'],
                ['Accuracy: change in fit error','DT: change in fit error'],['percentage points','milliseconds'],[2,2]):
            data=np.array([[next(c[key] for c in cells if c['label']==label and c['noise_percent']==round(noise*100)) for noise in NOISES] for label in range(4)])
            limit=max(float(np.max(abs(data))),.01)
            image=ax.imshow(data,cmap=cmap,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto')
            ax.set_xticks(range(5),[str(round(n*100)) for n in NOISES]);ax.set_yticks(range(4),CLASSES);ax.set_xlabel('Gray-pixel noise (%)')
            ax.set_title(title,loc='left',fontweight='semibold')
            for row in range(4):
                for col in range(5):
                    value=float(data[row,col]);value=0. if abs(value)<1e-10 else value
                    ax.text(col,row,f'{value:+.{decimals}f}' if value else '0.00',ha='center',va='center',
                        color='white' if abs(value)>limit*.64 else '#203040',fontsize=11,fontweight='semibold')
            cb=fig.colorbar(image,ax=ax,fraction=.045,pad=.035);cb.set_label('Error reduction ('+unit+')')
        fig.suptitle('Where the new connection is closer to the human mean',fontsize=17,fontweight='bold',y=.995)
        fig.text(.055,.03,'Green / positive: smaller absolute error. Red / negative: larger absolute error. Zero: no change in error.\nComputed separately for every class x noise cell from the same raw R1 comparisons; changes are descriptive, without a significance claim.',fontsize=9.5,color='#556273')
        fig.tight_layout(rect=(.015,.12,.995,.91),w_pad=2.8)
        fig.savefig(out/'W0_new_result_error_change.png',dpi=170);fig.savefig(out/'W0_new_result_error_change.svg');plt.close(fig)
        report=dict(schema='requested_reviewed_W0_CowRest_accuracy_DT_figures_v1',status='completed',recorded_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(regpath),native_review=reg['native_review'],numeric=pin(out/'plot_values.json'),
            plots=[pin(p) for p in sorted(out.glob('*.png'))]+[pin(p) for p in sorted(out.glob('*.svg'))],
            human_rows=14324,people=20,images_per_model=720,repeats=[0],all20_cell_accuracy_and_DT_errors_reproduce_independent_review=True,
            human_uncertainty='SEM of20participant means; no model SEM can be inferred from one repeat.',
            primary_accuracy_error_pp={r:100*v['accuracy_mae'] for r,v in metrics.items()},
            primary_DT_error_ms={r:1000*v['DT_mean_mae_s'] for r,v in metrics.items()},
            new_accuracy_error_increases=True,DT_error_change_is_small=True,source_model_and_observers_not_changed=True,
            goal_remains_paused=True,new_fit=0,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        put(out/'report.json',report)
    print(json.dumps(dict(report=pin(out/'report.json'),metrics=metrics,
        accuracy_cells_improved=[{k:c[k] for k in ['stimulus_class','noise_percent','accuracy_absolute_error_reduction_pp']} for c in cells if c['accuracy_absolute_error_reduction_pp']>1e-10],
        accuracy_cells_worse=[{k:c[k] for k in ['stimulus_class','noise_percent','accuracy_absolute_error_reduction_pp']} for c in cells if c['accuracy_absolute_error_reduction_pp']< -1e-10])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True);main(parser.parse_args().registration)
