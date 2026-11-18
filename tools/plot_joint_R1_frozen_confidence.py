"""User-requested R1 confidence display with unchanged reference-R3 mappings."""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean,stdev
import sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools import evaluate_masked_wang_confidence as pure


def manual_apply(mapping,gap):
    if mapping['kind']=='sigmoid':return 100/(1+math.exp(-(mapping['intercept']+mapping['slope']*math.log1p(gap))))
    x,y=mapping['x'],mapping['y']
    if gap<=x[0]:return y[0]
    if gap>=x[-1]:return y[-1]
    i=bisect_right(x,gap)-1
    return y[i]+(gap-x[i])/(x[i+1]-x[i])*(y[i+1]-y[i])


def collect(registration):
    reg=pure.checked(pure.pin(registration));prep=pure.checked(reg['prepared']);results=[]
    assert reg['candidate_confidence_fits']==reg['reference_confidence_refits']==0
    for task,spec in reg['tasks'].items():
        bank=pure.checked(spec['native_bank']);maps=pure.checked(spec['frozen_maps']);old=pure.checked(spec['prior_calibration_provenance'])
        target=pure.checked(prep['tasks'][task]['target']);selection=pure.checked(target['input_pins']['selection']);manifest=pure.checked(selection['dataset_manifest'])
        dataset=selection['datasets'][task];assert dataset['sha256']==target['input_pins']['dataset']['sha256']
        assert pure.pin(dataset['path'])['sha256']==dataset['sha256']
        with pure.physical(dataset['path']).open(encoding='utf-8-sig',newline='') as f:human=pure.human_view(list(csv.DictReader(f)),target,manifest['tasks'][task])
        assert bank['status']=='independently_verified_native_bank' and maps['reference_only']
        prior=old['model_records'][0];reference=bank['records'][0]
        assert reference['intrinsic_parameters']==prior['parameters'] and reference['class_gain_spec']==prior['class_gain_spec']
        original_R0=[r for r in pure.checked(prior['endpoints']) if r['repeat']==0]
        assert pure.checked(reference['endpoints'])==original_R0
        item=dict(task=task,classes=target['classes'],valid_C_rows=sum(map(len,human['images'].values())),C1_images=len(human['masked']),families={},coverage={},sources=spec)
        for family in reg['families']:
            fit=maps['families'][family];assert fit['valid'];mapping=fit['parameters'];mapping_before=json.dumps(mapping,sort_keys=True)
            report=dict(mapping=mapping,arms={})
            for role,record in zip(('reference','candidate'),bank['records'],strict=True):
                assert record['repeat_ids']==[0] and record['native_controls_eligible']
                rows=pure.checked(record['endpoints']);assert len(rows)==target['images'] and {(r['repeat'],r['index']) for r in rows}=={(0,i) for i in target['image_ids']}
                grouped=defaultdict(list);undefined=0;max_error=0.;raw_gaps=[];predictions=[]
                for row in rows:
                    assert target['image_metadata'][str(row['index'])]==[row['source_id'],row['noise_level'],row['label']]
                    if row['index'] not in human['masked']:continue
                    if row['choice']<0:undefined+=1;continue
                    gap=row['gap_hz'];assert math.isfinite(gap) and gap>=0
                    confidence=float(pure.apply(mapping,[gap])[0]);check=manual_apply(mapping,gap)
                    max_error=max(max_error,abs(confidence-check));assert max_error<1e-10 and 0<=confidence<=100
                    grouped[row['noise_level'],row['label']].append(confidence);raw_gaps.append(gap);predictions.append(dict(index=row['index'],gap_hz=gap,confidence=confidence))
                cells=[]
                for key,h in human['cells'].items():
                    assert grouped[key]
                    persons={p:fmean(values) for p,values in human['groups'][key].items()};assert len(persons)==20
                    cells.append(dict(noise_level=key[0],label=key[1],human_mean=h['mean'],human_SEM=h['SEM'],human_person_means=persons,native_mean=fmean(grouped[key]),native_unique_paths=len(grouped[key])))
                mae=fmean(abs(c['native_mean']-c['human_mean']) for c in cells)
                report['arms'][role]=dict(cells=cells,MAE_confidence_points=mae,predictions=predictions,maximum_mapping_replay_error=max_error)
                item['coverage'][role]=dict(full_native_images=len(rows),C1_images=len(human['masked']),C1_unique_paths=len(predictions),undefined_C1_paths=undefined)
            assert json.dumps(mapping,sort_keys=True)==mapping_before
            item['families'][family]=report
        results.append(item)
    return results


def series(cells,label,role):
    means,errors=[],[]
    for noise in pure.NOISES:
        part=[c for c in cells if c['noise_level']==noise and (label is None or c['label']==label)]
        if role=='human':
            people=sorted(part[0]['human_person_means']);draws=[fmean(c['human_person_means'][p] for c in part) for p in people]
            means.append(fmean(draws));errors.append(stdev(draws)/math.sqrt(20))
        else:means.append(fmean(c['native_mean'] for c in part))
    return means,errors


def render(tasks,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for pooled in (True,False):
        groups=[tasks] if pooled else [[task] for task in tasks]
        for group in groups:
            n=2 if pooled else len(group[0]['classes']);fig,axes=plt.subplots(n,2,figsize=(13,3.1*n+2.7),squeeze=False,sharex=True,sharey=True)
            fig.subplots_adjust(top=.78 if pooled else .83,bottom=.15,hspace=.4,wspace=.19)
            fig.suptitle('Latest reviewed native R1 | frozen confidence mappings' if pooled else f"{len(group[0]['classes'])}-choice | confidence by class",y=.97,fontsize=18,fontweight='bold')
            fig.text(.5,.925,'Same previous reference-only maps; no new calibration or circuit selection',ha='center')
            handles=[]
            for row in range(n):
                task=group[row] if pooled else group[0];label=None if pooled else row
                for col,family in enumerate(('sigmoid','histogram')):
                    ax=axes[row,col];fit=task['families'][family]
                    for role,color,marker,line in [('human','#192d41','o','-'),('reference','#8c97a4','^','--'),('candidate','#008c95','s','--')]:
                        cells=fit['arms']['reference' if role=='human' else role]['cells'];means,errors=series(cells,label,role)
                        xs=[100*x for x in pure.NOISES]
                        if role=='human':h=ax.errorbar(xs,means,yerr=errors,color=color,marker=marker,linestyle=line,capsize=3,linewidth=1.8,label=role)
                        else:h,=ax.plot(xs,means,color=color,marker=marker,linestyle=line,linewidth=1.8,label=role)
                        if row==col==0:handles.append(h)
                    title=f"{len(task['classes'])}-choice pooled" if pooled else task['classes'][row].capitalize()
                    ax.set_title(title+' · '+('Parametric (sigmoid)' if family=='sigmoid' else 'Histogram matching'))
                    ax.set_ylim(0,103);ax.set_ylabel('Confidence (0–100)');ax.set_xticks(xs);ax.set_xlabel('Gray-pixel noise (%)');ax.grid(alpha=.25)
                    if pooled:ax.text(.02,.035,f"MAE: reference {fit['arms']['reference']['MAE_confidence_points']:.2f} · tested {fit['arms']['candidate']['MAE_confidence_points']:.2f} points",transform=ax.transAxes,fontsize=9,color='#586372')
            fig.legend(handles,['Human C1 mean ± SEM','Reference circuit · R1','Tested circuit · R1'],loc='upper center',bbox_to_anchor=(.5,.875),ncol=3,frameon=False)
            fig.text(.075,.075,'Fixed C1 mask. Human bars: between-person SEM (20 people); native R1 has no repeat SEM. No imputed ties/timeouts.',fontsize=9)
            fig.text(.075,.041,'Descriptive diagnostic only; both mapping families displayed. Confidence is outside circuit cost and selection.',fontsize=9,color='#94471e')
            fig.savefig(out/('joint_R1_confidence_pooled.png' if pooled else group[0]['task']+'_joint_R1_confidence_by_class.png'),dpi=170,facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();data=collect(a.registration);a.output.mkdir();render(data,a.output)
    (a.output/'plot_data_private.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    result=dict(schema='frozen_reference_mapping_native_joint_R1_confidence_display_v1',registration=pure.pin(a.registration),code=pure.pin(__file__),
        tasks=[dict(task=t['task'],valid_C_rows=t['valid_C_rows'],C1_images=t['C1_images'],coverage=t['coverage'],MAE={f:{r:a['MAE_confidence_points'] for r,a in v['arms'].items()} for f,v in t['families'].items()}) for t in data],
        files=[pure.pin(f) for f in a.output.glob('*.png')],new_calibrations=0,new_native_runs=0,cost_or_selection_changes=0,accepted=False)
    (a.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
