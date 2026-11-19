"""Requested archive-best single-identity raw choices and fixed confidence; no new fitting."""
import argparse,collections,csv,hashlib,json,math,os,statistics,sys,time
from bisect import bisect_right
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
NOISES=[.68,.74,.80,.86,.92]


def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(path):return json.loads(Path(path).read_bytes())


def checked(value):assert pin(value['path'])['sha256']==value['sha256'];return read(value['path'])


def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def manual_apply(mapping,gap):
    if mapping['kind']=='sigmoid':return 100/(1+math.exp(-(mapping['intercept']+mapping['slope']*math.log1p(gap))))
    x,y=mapping['x'],mapping['y']
    assert mapping['kind']=='histogram' and all(b>a for a,b in zip(x,x[1:]))
    if gap<=x[0]:return y[0]
    if gap>=x[-1]:return y[-1]
    j=bisect_right(x,gap)-1
    return y[j]+(gap-x[j])/(x[j+1]-x[j])*(y[j+1]-y[j])


def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for value in reg['pins']:assert pin(value['path'])['sha256']==value['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from tools import evaluate_masked_wang_confidence as pure
        import numpy as np
        tasks=[];prediction_checks=0;max_replay_difference=0.
        for task,spec in reg['tasks'].items():
            review=checked(spec['native_review']);assert review['status']=='passed' and not review['accepted']
            bank=checked(spec['native_bank']);assert review['verified_bank']['sha256']==spec['native_bank']['sha256'];target=checked(spec['target']);k=len(target['classes']);n=target['images']
            assert (task,k,n) in [('3class',3,540),('4class',4,720)]
            records={role:bank['records'][index] for role,index in spec['record_indices'].items()};assert set(records)=={'reference','candidate'}
            rows={role:checked(record['endpoints']) for role,record in records.items()}
            for role,values in rows.items():
                assert len(values)==n and {(r['index'],r['repeat']) for r in values}=={(i,0) for i in range(n)}
                for r in values:
                    assert target['image_metadata'][str(r['index'])]==[r['source_id'],r['noise_level'],r['label']]
                    assert r['total_neurons']==1000*k and r['native_protocol_sha256']=='5acc69aa48f031a2f8601f5b62a827df1e32d609c15324c80e22a8ff8450b65f'
            selection=checked(target['input_pins']['selection']);manifest=checked(selection['dataset_manifest'])
            dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
            with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:human_rows=list(csv.DictReader(f))
            human_C=pure.human_view(human_rows,target,manifest['tasks'][task])
            people=human_C['participants'];assert len(people)==20
            grouped=collections.defaultdict(lambda:collections.defaultdict(list))
            for r in human_rows:
                assert r['valid_choice']==r['valid_DT']=='True'
                grouped[int(r['true_label_vision']),float(r['noise_level'])][r['subject_id']].append(int(r['choice_vision'])==int(r['true_label_vision']))
            maps=checked(spec['frozen_maps']);assert maps['reference_only'] and maps['selected_family'] is None
            map_snapshot=Path(spec['frozen_maps']['path']).read_bytes()
            predictions={family:{} for family in ('sigmoid','histogram')};coverage={}
            for role,values in rows.items():
                unique=[r for r in values if r['index'] in human_C['masked'] and r['choice']>=0]
                coverage[role]=dict(full_native_images=n,C1_images=len(human_C['masked']),C1_unique_paths=len(unique),
                    C1_undefined_paths=len(human_C['masked'])-len(unique),C1_ties=sum(r['tie'] for r in values if r['index'] in human_C['masked']),
                    C1_timeouts=sum(r['timeout'] for r in values if r['index'] in human_C['masked']))
                for family in ('sigmoid','histogram'):
                    fit=maps['families'][family];assert fit['valid']
                    mapping=fit['parameters'];gaps=[r['gap_hz'] for r in unique]
                    assert all(math.isfinite(g) and g>=0 for g in gaps)
                    computed=pure.apply(mapping,gaps);manual=[manual_apply(mapping,g) for g in gaps]
                    for r,a,b in zip(unique,computed,manual,strict=True):
                        difference=abs(float(a)-b);assert difference<1e-10 and 0<=a<=100
                        prediction_checks+=1;max_replay_difference=max(max_replay_difference,difference)
                    by_cell=collections.defaultdict(list)
                    for r,value in zip(unique,computed,strict=True):by_cell[r['label'],r['noise_level']].append(float(value))
                    predictions[family][role]=by_cell
            assert Path(spec['frozen_maps']['path']).read_bytes()==map_snapshot
            cells=[];private_subject_means={}
            for label in range(k):
                for noise in NOISES:
                    assert set(grouped[label,noise])==set(people)
                    subjects=[statistics.fmean(grouped[label,noise][p]) for p in people]
                    cgroups=human_C['groups'][noise,label];assert set(cgroups)==set(people)
                    csubjects=[statistics.fmean(cgroups[p]) for p in people]
                    human_mean=[100*statistics.fmean(subjects),statistics.fmean(csubjects),statistics.fmean(csubjects)]
                    human_sem=[100*statistics.stdev(subjects)/math.sqrt(20),statistics.stdev(csubjects)/math.sqrt(20),statistics.stdev(csubjects)/math.sqrt(20)]
                    native={}
                    for role,values in rows.items():
                        part=[r for r in values if r['label']==label and r['noise_level']==noise];assert len(part)==36
                        assert predictions['sigmoid'][role][label,noise] and predictions['histogram'][role][label,noise]
                        native[role]=[100*sum(r['choice']==label for r in part)/36,
                            statistics.fmean(predictions['sigmoid'][role][label,noise]),statistics.fmean(predictions['histogram'][role][label,noise])]
                    frozen=next(c for c in target['cells'] if c['label']==label and c['noise_level']==noise)
                    assert abs(human_mean[0]/100-frozen['choice'][label])<1e-12
                    assert abs(human_mean[1]-human_C['cells'][noise,label]['mean'])<1e-12
                    cell=dict(label=label,stimulus_class=target['classes'][label].capitalize(),noise_percent=round(noise*100),
                        human_mean=human_mean,human_SEM=human_sem,reference=native['reference'],candidate=native['candidate'],
                        confidence_unique_paths={r:len(predictions['sigmoid'][r][label,noise]) for r in rows})
                    cells.append(cell);private_subject_means[label,noise]=[[100*v for v in subjects],csubjects,csubjects]
            scores={role:checked(receipt) for role,receipt in spec['scores'].items()}
            for role in rows:
                accuracy_error=statistics.fmean(abs(c[role][0]-c['human_mean'][0]) for c in cells)/100
                assert abs(accuracy_error-scores[role]['metrics']['accuracy_mae'])<1e-12
            pooled=[]
            for noise in NOISES:
                human_draws=[[statistics.fmean(private_subject_means[label,noise][metric][p] for label in range(k)) for p in range(20)] for metric in range(3)]
                cells_here=[c for c in cells if c['noise_percent']==round(noise*100)]
                pooled.append(dict(noise_percent=round(noise*100),human_mean=[statistics.fmean(v) for v in human_draws],
                    human_SEM=[statistics.stdev(v)/math.sqrt(20) for v in human_draws],
                    reference=[statistics.fmean(c['reference'][m] for c in cells_here) for m in range(3)],
                    candidate=[statistics.fmean(c['candidate'][m] for c in cells_here) for m in range(3)]))
            confidence_MAE={family:{role:statistics.fmean(abs(c[role][1+f]-c['human_mean'][1+f]) for c in cells) for role in rows}
                for f,family in enumerate(('sigmoid','histogram'))}
            tasks.append(dict(task=task,classes=target['classes'],images=n,human_rows=len(human_rows),people=20,
                C1_images=len(human_C['masked']),valid_C_rows=sum(map(len,human_C['images'].values())),coverage=coverage,
                sources=spec,model_label=spec['model_label'],frozen_maps=spec['frozen_maps'],confidence_MAE=confidence_MAE,
                cells=cells,pooled=pooled,metrics_order=['accuracy_percent','confidence_sigmoid_0_100','confidence_histogram_0_100']))
        out=Path(reg['output']);out.mkdir()
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
            'axes.labelsize':10.5,'axes.titlesize':12.5,'figure.facecolor':'white'})
        metric_names=['Choice accuracy','Confidence | fixed sigmoid','Confidence | fixed histogram']
        axis_records=[]
        def draw(ax,part,metric,label):
            xs=[c['noise_percent'] for c in part]
            ax.plot(xs,[c['reference'][metric] for c in part],'^--',color='#929bab',lw=3.0,markersize=7.5,label='Reference',zorder=2,clip_on=False)
            ax.plot(xs,[c['candidate'][metric] for c in part],'-s',color='#008b91',lw=2.0,markersize=5.2,markerfacecolor='white',markeredgewidth=1.6,label='Lowest measured raw accuracy error (R1)',zorder=3,clip_on=False)
            ax.errorbar(xs,[c['human_mean'][metric] for c in part],yerr=[c['human_SEM'][metric] for c in part],fmt='o-',
                color='#223247',lw=1.9,markersize=5,capsize=3.2,elinewidth=1.2,label='Human mean +/- SEM',zorder=4,clip_on=False)
            lower=min(min(c['reference'][metric],c['candidate'][metric],c['human_mean'][metric]-c['human_SEM'][metric]) for c in part)
            upper=max(max(c['reference'][metric],c['candidate'][metric],c['human_mean'][metric]+c['human_SEM'][metric]) for c in part)
            padding=max(3.,.11*(upper-lower));lo=max(0.,5*math.floor((lower-padding)/5));hi=min(100.,5*math.ceil((upper+padding)/5))
            if hi-lo<15:
                lo=max(0.,lo-5);hi=min(100.,hi+5)
            assert lo<=lower+1e-12 and hi>=min(100,upper)-1e-12
            ax.set_ylim(lo,hi);ax.set_xlim(66,94);ax.set_xticks(xs)
            ax.set_title(label+' | '+metric_names[metric],loc='left',fontweight='semibold')
            ax.set_xlabel('Gray-pixel noise (%)');ax.set_ylabel('Correct choices (%)' if metric==0 else 'Confidence (0-100)');ax.grid(alpha=.20)
            axis_records.append(dict(panel=label,metric=metric_names[metric],Y_min=lo,Y_max=hi,all_curves_and_human_SEM_included=True))
        main=[];individual=[]
        configurations=[('pooled_3class_4class',[(task,None) for task in tasks],(17.0,8.2))]
        configurations += [(task['task']+'_by_class',[(task,label) for label in range(len(task['classes']))],(17.,3.3*len(task['classes'])+1.7)) for task in tasks]
        for name,panels,size in configurations:
            fig,axes=plt.subplots(len(panels),3,figsize=size,squeeze=False)
            for row,(task,label) in enumerate(panels):
                part=task['pooled'] if label is None else [c for c in task['cells'] if c['label']==label]
                title=f"{len(task['classes'])}-choice pooled" if label is None else task['classes'][label].capitalize()
                for metric in range(3):draw(axes[row,metric],part,metric,title)
            handles,labels=axes[0,0].get_legend_handles_labels();order=[2,0,1]
            fig.suptitle('Archive-best measured raw Wang accuracy | one identity per task',fontsize=20,fontweight='bold',y=.995)
            fig.legend([handles[j] for j in order],[labels[j] for j in order],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.955 if len(panels)>2 else .93),fontsize=11)
            fig.tight_layout(rect=(.005,.10,.995,.92 if len(panels)>2 else .87),h_pad=2.4,w_pad=2.0)
            fig.text(.045,.023,'Accuracy: all 540 / 720 images. Confidence: fixed C1 masks (418 / 558 images); undefined native choices have no confidence.\nBoth prior confidence maps are frozen: sigmoid primary, histogram control. Raw choices have no trained choice decoder.\nHuman bars: SEM across20people. Wang: R1, no repeat SEM. Lowest measured accuracy error; choice guards still fail. Same-cohort exploratory.',fontsize=9.3,color='#566373')
            for suffix in ('.png','.svg'):fig.savefig(out/(name+suffix),dpi=165)
            plt.close(fig);main += [pin(out/(name+s)) for s in ('.png','.svg')]
        for task in tasks:
            for label,cls in enumerate(task['classes']):
                fig,axes=plt.subplots(1,3,figsize=(17,4.4));part=[c for c in task['cells'] if c['label']==label]
                for metric in range(3):draw(axes[metric],part,metric,cls.capitalize())
                handles,labels=axes[0].get_legend_handles_labels();order=[2,0,1]
                fig.legend([handles[j] for j in order],[labels[j] for j in order],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.98))
                fig.tight_layout(rect=(.005,.10,.995,.87));fig.text(.045,.025,'Raw native choices; fixed prior confidence maps, no refitting. Human SEM; modelR1 has no repeatSEM. C1 applies only to confidence.',fontsize=9,color='#566373')
                p=out/(task['task']+'_'+cls+'_accuracy_confidence.png');fig.savefig(p,dpi=160);plt.close(fig);individual.append(pin(p))
        put(out/'plot_values.json',dict(schema='archive_best_raw_native_psychometric_confidence_values_v1',
            tasks=tasks,axis_limits=axis_records,per_person_human_arrays_saved=False,all_families_shown_without_selection=True))
        zip_path=out/'all_psychometric_confidence_plots.zip'
        with ZipFile(zip_path,'x',compression=ZIP_DEFLATED,compresslevel=6) as archive:
            for p in sorted(out.glob('*.png')):archive.write(p,arcname=p.name)
        report=dict(schema='archive_best_raw_native_psychometric_confidence_display_v1',status='completed',recorded_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(regpath),archive_audit=reg['archive_selection'],numeric=pin(out/'plot_values.json'),main_plots=main,individual_class_plots=individual,download_zip=pin(zip_path),
            tasks=[{key:task[key] for key in ['task','images','human_rows','people','C1_images','valid_C_rows','coverage','confidence_MAE','model_label']} for task in tasks],
            confidence_prediction_dual_implementation_checks=prediction_checks,maximum_mapping_replay_error=max_replay_difference,
            both_raw_accuracy_MAEs_reproduce_independent_reviews=True,previous_maps_byte_exact_unchanged=True,
            confidence_is_exploratory_transfer_of_previous_reference_calibration=True,no_final_fit_or_new_native_confidence_acceptance_claimed=True,
            new_confidence_or_observer_fits=0,new_family_selection=False,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,goal_remains_paused=True,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        put(out/'report.json',report)
    print(json.dumps(dict(report=pin(out/'report.json'),tasks=report['tasks'],main_files=[x['path'] for x in main if x['path'].endswith('.png')],mapping_checks=prediction_checks)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
