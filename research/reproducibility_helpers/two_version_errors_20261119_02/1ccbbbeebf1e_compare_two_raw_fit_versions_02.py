"""Compare saved raw Wang versions and last registered stopping criteria; no fitting."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0, str(R))


def pin(path):
    p=Path(path).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256']
    return read(receipt['path'])


def save(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def params_equal(a,b):
    return set(a)==set(b) and all(abs(a[k]-b[k])<1e-10 for k in a)


def run(regpath):
    cpu,wall=time.process_time(),time.monotonic()
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        old=checked(reg['attached_DT_accuracy']);oldC=checked(reg['attached_confidence'])
        newest=checked(reg['latest_confidence']);newvalues=checked(reg['latest_plot_values'])
        last_goal=checked(reg['last_registered_criteria']);targets=checked(reg['human_targets'])
        direct=checked(reg['direct_bank_review']);latest_reg=checked(reg['latest_registration'])
        assert last_goal['objective']['confidence_in_cost'] is False
        assert last_goal['objective']['formula']=='max(accuracy_MAE/mAccuracy, DT_mean_MAE_s/mDT)'
        confidence_resamples=checked(targets['confidence_resamples'])
        assert confidence_resamples['iterations']==200 and confidence_resamples['masks_fixed'] is True
        out=Path(reg['output']);out.mkdir()
        rows=[];max_human_replay_error=0.
        for task in ('3class','4class'):
            a=next(t for t in old['tasks'] if t['task']==task)
            ac=next(t for t in oldC['tasks'] if t['task']==task)
            bc=next(t for t in newest['tasks'] if t['task']==task)
            values=next(t for t in newvalues['tasks'] if t['task']==task)
            spec=latest_reg['tasks'][task];bscore=checked(spec['scores']['candidate'])
            target=checked(spec['target']);margin=targets['tasks'][task]['margins']
            assert margin['accuracy']==target['margins']['accuracy']
            assert margin['DT']==target['margins']['DT']
            assert targets['tasks'][task]['source_dataset']['sha256']==target['input_pins']['dataset']['sha256']
            assert ac['C1_images']==bc['C1_images']==targets['tasks'][task]['C_valid_images']
            assert ac['valid_C_rows']==bc['valid_C_rows']
            for c in values['cells']:
                n=target['noise_levels'].index(c['noise_percent']/100)
                max_human_replay_error=max(max_human_replay_error,abs(c['human_mean'][1]-targets['tasks'][task]['human']['C'][c['label']][n]))
            assert max_human_replay_error<1e-10
            old_review=checked(reg['attached_native_reviews'][task]);abank=checked(old_review['verified_bank'])
            bbank=checked(spec['native_bank'])
            for name,bank,score,maps in (
                ('Your supplied version',abank,a['native'][1],ac['MAE']),
                ('Latest minimum accuracy/DT cost',bbank,bscore['metrics'],bc['confidence_MAE'])):
                rec=bank['records'][1]
                input_id=rec.get('working_head_sha256',rec.get('selected_head_sha256',rec.get('input_identity_sha256')))
                matching=[v for v in direct['rankings'] if v['task']==task
                    and v['input_head_sha256']==input_id
                    and params_equal(v['intrinsic_parameters'],rec['intrinsic_parameters'])
                    and v['class_gain_spec']==rec['class_gain_spec']]
                assert matching,'Exact identity missing from direct repetition audit'
                most=max(matching,key=lambda v:len(v['repeat_ids']))
                if name.startswith('Your'):
                    acc,dt=score['accuracy_MAE'],score['DT_MAE_s']
                else:acc,dt=score['accuracy_mae'],score['DT_mean_mae_s']
                C,C_hist=maps['sigmoid']['candidate'],maps['histogram']['candidate']
                norm=dict(accuracy=acc/margin['accuracy'],DT=dt/margin['DT'],C=C/margin['C'],C_hist=C_hist/margin['C'])
                J=max(norm['accuracy'],norm['DT'])
                expectedJ=a['native'][1]['J'] if name.startswith('Your') else bscore['objective']['J']
                assert abs(J-expectedJ)<1e-12
                delta=max(0.,acc-margin['accuracy'])
                rows.append(dict(task=task,version=name,R1_accuracy_MAE_pp=100*acc,R1_DT_MAE_ms=1000*dt,
                    R1_C_primary_MAE_points=C,R1_C_histogram_MAE_points=C_hist,
                    HH_accuracy_pp=100*margin['accuracy'],HH_DT_ms=1000*margin['DT'],HH_C_diagnostic=margin['C'],
                    normalized=norm,J=J,accuracy_point_pass=norm['accuracy']<=1,DT_point_pass=norm['DT']<=1,
                    C_primary_diagnostic_pass=norm['C']<=1,C_histogram_diagnostic_pass=norm['C_hist']<=1,
                    accuracy_gap_above_HH_pp=100*delta,accuracy_percent_above_HH=100*max(0,norm['accuracy']-1),
                    required_current_accuracy_error_reduction_percent=100*delta/acc,
                    displayed_repeats=1,largest_verified_complete_bank_repeats=len(most['repeat_ids']),
                    exact_identity_most_repeated=most['bank'],most_repeated_metrics=most['metrics'],
                    final_R10_required=10,additional_repeats_if_identity_is_qualified_and_locked=10-len(most['repeat_ids']),
                    candidate_bank=pin(spec['native_bank']['path']) if not name.startswith('Your') else old_review['verified_bank'],
                    scientific_final_acceptance=False,confidence_not_a_formal_stopping_gate=True))
        assert [r['largest_verified_complete_bank_repeats'] for r in rows]==[3,1,3,1]
        save(out/'comparison.json',dict(schema='two_raw_native_fit_versions_errors_and_stopping_distance_v1',rows=rows,
            errors_are_equal_weight_class_noise_MAEs=True,paired_R1_views_for_fair_graph_comparison=True,
            displayed_R1_not_all_available_repetitions=True,confidence_common_C1_image_masks_verified=True,
            maximum_human_confidence_mean_replay_error=max_human_replay_error,
            same_reference_only_confidence_maps_no_refits=True,new_acceptance_thresholds_introduced=False,
            last_registered_criteria_only_app_goal_was_cleared=True))
        fields=[k for k,v in rows[0].items() if not isinstance(v,dict)]
        with (out/'error_table.csv').open('x',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,
            'axes.spines.right':False,'figure.facecolor':'white','svg.fonttype':'none'})
        colors=['#4779b4','#008b91'];columns=[('accuracy','Choice accuracy'),('DT','Mean DT'),('C','Confidence | sigmoid'),('C_hist','Confidence | histogram')]
        fig,axes=plt.subplots(2,4,figsize=(17.2,8.4),squeeze=False,sharey=True)
        maximum=max(r['normalized'][key] for r in rows for key,_ in columns)
        for row,task in enumerate(('3class','4class')):
            cases=[r for r in rows if r['task']==task]
            for col,(key,title) in enumerate(columns):
                ax=axes[row,col];vals=[r['normalized'][key] for r in cases]
                ax.bar([0,1],vals,color=colors,width=.58)
                ax.axhline(1,color='#b44a39' if col<2 else '#ba8b28',ls='--',lw=1.5)
                for j,(v,r) in enumerate(zip(vals,cases)):
                    raw={'accuracy':r['R1_accuracy_MAE_pp'],'DT':r['R1_DT_MAE_ms'],'C':r['R1_C_primary_MAE_points'],'C_hist':r['R1_C_histogram_MAE_points']}[key]
                    units=' pp' if key=='accuracy' else ' ms' if key=='DT' else ' points'
                    ax.text(j,v+.035,f'{v:.3f} x\n{raw:.2f}{units}',ha='center',fontsize=10)
                ax.set_xticks([0,1],['Your version','Latest A/DT minimum']);ax.tick_params(axis='x',labelsize=9)
                ax.set_ylim(0,max(1.75,maximum+.30));ax.set_title(f'{task[0]} choices | {title}',fontsize=12)
                ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
                if col==0:ax.set_ylabel('Error / human-human reference margin')
        fig.suptitle('Two measured raw Wang versions | distance from the last registered criteria',fontsize=18,weight='bold',y=.98)
        fig.text(.5,.925,'Height1 = human-human reference margin. Accuracy/DT: formal point-estimate limits. Confidence: diagnostic only.',ha='center',fontsize=11)
        fig.subplots_adjust(left=.07,right=.985,top=.83,bottom=.13,wspace=.25,hspace=.50)
        fig.text(.07,.035,'Same paired R1 views as the supplied figures; no neural uncertainty bars inferred from one repeat. Both supplied identities also have R3 banks.\nConfidence families are both shown; no map refitting or family selection. Model acceptance additionally needs scientific choice guards and a locked full-image R10.',fontsize=9,color='#536374')
        for ext in ('.png','.svg'):fig.savefig(out/('normalized_error_comparison'+ext),dpi=175)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(17,5.2));ax.axis('off')
        table_rows=[];row_colors=[]
        for task in ('3class','4class'):
            rr=[r for r in rows if r['task']==task];first=rr[0]
            table_rows.append([task[0]+' choices','Human-human margin',f"{first['HH_accuracy_pp']:.2f}",f"{first['HH_DT_ms']:.2f}",f"{first['HH_C_diagnostic']:.2f}",f"{first['HH_C_diagnostic']:.2f}",'1.000','10 required'])
            row_colors.append('#eef1f4')
            for r in rr:
                table_rows.append([task[0]+' choices','Your version' if r['version'].startswith('Your') else 'Latest A/DT minimum',
                    f"{r['R1_accuracy_MAE_pp']:.2f}",f"{r['R1_DT_MAE_ms']:.2f}",f"{r['R1_C_primary_MAE_points']:.2f}",
                    f"{r['R1_C_histogram_MAE_points']:.2f}",f"{r['J']:.3f}",str(r['largest_verified_complete_bank_repeats'])])
                row_colors.append('#ffffff')
        tab=ax.table(cellText=table_rows,colLabels=['Task','Version / limit','Accuracy MAE\n(pp)','DT MAE\n(ms)','Confidence MAE\nsigmoid*','Confidence MAE\nhistogram*','J: max(A,DT)\nnormalized','Identity repeats\navailable'],
            cellLoc='center',colWidths=[.075,.195,.105,.105,.13,.13,.125,.12],bbox=[.01,.16,.98,.65])
        tab.auto_set_font_size(False);tab.set_fontsize(11)
        for (r,c),cell in tab.get_celld().items():
            cell.set_edgecolor('#d9dfe5')
            if r==0:cell.set_facecolor('#223247');cell.get_text().set_color('white')
            else:cell.set_facecolor(row_colors[r-1])
        fig.suptitle('Absolute errors relative to the same filtered human data',fontsize=19,weight='bold',y=.98)
        fig.text(.035,.055,'Lower error is better. *Confidence margins are diagnostic, outside the last formal stopping cost. All four displayed accuracy errors exceed their human-human margin.\nErrors use the R1 views; the final column gives the largest complete verified bank for that exact identity. No listed identity is an accepted final fit.',fontsize=10,color='#536374')
        for ext in ('.png','.svg'):fig.savefig(out/('absolute_error_table'+ext),dpi=175)
        plt.close(fig)
        figures=[pin(p) for p in sorted(out.iterdir()) if p.suffix in ('.png','.svg')]
        zpath=out/'two_versions_errors_and_limits.zip'
        with ZipFile(zpath,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for p in [out/'comparison.json',out/'error_table.csv',*sorted(out.glob('*.png'))]:z.write(p,arcname=p.name)
        save(out/'report.json',dict(schema='requested_two_version_error_table_and_readiness_review_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(regpath),comparison=pin(out/'comparison.json'),CSV=pin(out/'error_table.csv'),figures=figures,download=pin(zpath),
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,app_goal_cleared=True,no_goal_created_or_resumed=True,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall))
    print(json.dumps(dict(report=pin(out/'report.json'),rows=rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
