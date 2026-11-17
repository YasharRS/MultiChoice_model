"""Test the fixed 91 whole-trial omissions against unchanged native Wang outputs."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import time
from collections import Counter,defaultdict

for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'human_preprocessing_20261117_01'
BASE=Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')

def pin(path):
    path=Path(path)
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(path.resolve()),sha256=sha,bytes=path.stat().st_size)

def read(path):return json.loads(Path(path).read_bytes())

def save(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def native_conditions(task,model):
    p=BASE/f'work/continuous_wang_20261116_v50/hosted_review_v3_01/{task}/review.json'
    r=read(p)
    match=[s for s in r['measured_reports'] if s.get('repeat_ids')==[0,1,2]
           and s.get('parameters')==model['parameters'] and s.get('actual_native_objective')
           and s.get('complete_coverage') and s.get('native_controls_eligible')]
    if len(match)!=1:raise ValueError('Expected the exact previous R3 native candidate')
    return match[0],pin(p)

def main():
    started=time.perf_counter();cpu=time.process_time()
    if (OUT/'report.json').exists():raise FileExistsError('Preserve existing whole-trial review')
    if shutil.disk_usage(OUT).free<30*1024**2:raise RuntimeError('Need 30 MiB for retained data and figures')
    protocol=read(OUT/'protocol.json');previous=read(PREVIOUS/'comparison.json')
    if pin(PREVIOUS/'thresholds.json')['sha256']!=protocol['frozen_thresholds_sha256']:
        raise ValueError('Frozen outlier IDs changed')
    excluded=set(read(PREVIOUS/'thresholds.json')['primary_excluded_trial_ids'])
    if len(excluded)!=91:raise ValueError('Expected the same 91 IDs')
    source=Path(previous['source']['path'])
    if pin(source)['sha256']!=protocol['source_csv_sha256']:raise ValueError('Canonical source changed')
    helper=PREVIOUS/'preprocess_compare.py'
    spec=importlib.util.spec_from_file_location('prior_DT_sensitivity_helpers',helper)
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    pp=h.pp
    original=pp.read_rows(source)
    with source.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;lexical=list(reader)
    retained=[r for r in lexical if r['trial_id'] not in excluded]
    removed=[r for r in lexical if r['trial_id'] in excluded]
    if len(retained)!=25109 or len(removed)!=91:raise ValueError('Unexpected removal count')
    datafile=OUT/'trials_retained.csv'
    with datafile.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(retained)
    with datafile.open(encoding='utf-8',newline='') as f:exported=list(csv.DictReader(f))
    if exported!=retained:raise ValueError('Retained values changed in export')
    rows=pp.read_rows(datafile)
    if Counter(r['task'] for r in rows)!=protocol['expected_task_rows']:raise ValueError('Wrong retained task sizes')
    save(OUT/'excluded_trials_private.json',dict(source=pin(source),fixed_rule=pin(PREVIOUS/'protocol.json'),
         trial_ids=sorted(excluded),reason='Previously frozen extreme slow DT flag; whole-trial sensitivity only'))
    print(json.dumps(dict(stage='retained_dataset_written',retained=len(rows),removed=len(removed))),flush=True)
    tasks={};resamples={}
    for task,old in previous['tasks'].items():
        k=len(old['classes']);part=[r for r in rows if r['task']==task]
        grid=pp.make_grid(part,k);summary=pp.grid_summary(grid)
        if len(grid['subjects'])!=20 or any(len(s)!=36 for s in grid['sources']):
            raise ValueError('An original participant or source disappeared')
        image_counts=Counter(int(r['vision_sample_index']) for r in part)
        cell_counts=Counter((r['subject_id'],r['true_label_vision'],r['noise_level']) for r in part)
        if len(image_counts)!=old['images'] or len(cell_counts)!=20*k*5:raise ValueError('Lost image/cell support')
        margins,samples=h.bootstrap_margins(grid,3003475188 if k==3 else 3791137992)
        resamples[task]=samples
        native,native_pin=native_conditions(task,old['model'])
        metrics={}
        for arm in ('candidate','reference'):
            model=np.asarray(old['native_curves'][arm]['mean'])
            human_accuracy=summary['accuracy'].reshape(5,k).T
            human_DT=summary['DT'].reshape(5,k).T
            ea=float(np.mean(np.abs(model[...,0]/100-human_accuracy)))
            edt=float(np.mean(np.abs(model[...,1]/1000-human_DT)))
            keyed={(r['label'],r['noise_level']):r for r in native['arms'][arm]['conditions']}
            mc=np.array([keyed[c,n]['model']['C'] for n in pp.NOISES for c in range(k)])
            matrix=np.asarray([keyed[c,n]['model_response'] for n in pp.NOISES for c in range(k)])
            midpoint=(matrix+summary['matrix'])/2
            with np.errstate(divide='ignore',invalid='ignore'):
                terms=np.where(matrix>0,matrix*np.log(matrix/midpoint),0)
                terms+=np.where(summary['matrix']>0,summary['matrix']*np.log(summary['matrix']/midpoint),0)
            jsd=float(np.mean(.5*terms.sum(1))/np.log(2))
            c_error=float(np.mean(np.abs(mc-summary['C'])))
            metrics[arm]=dict(accuracy_mae=ea,DT_mean_mae_s=edt,choice_jsd=jsd,C_mean_mae=c_error,
                accuracy_error_over_margin=ea/margins['accuracy'],DT_error_over_margin=edt/margins['DT'],
                accuracy_within_margin=ea<=margins['accuracy'],DT_within_margin=edt<=margins['DT'],
                accuracy_and_DT_within_margins=ea<=margins['accuracy'] and edt<=margins['DT'])
        hc,pc=h.human_curves(grid,summary)
        counts=[]
        original_task=[r for r in original if r['task']==task]
        for c in range(k):
            for n in pp.NOISES:
                total=sum(r['true_label_vision']==c and r['noise_level']==n for r in original_task)
                nret=sum(r['true_label_vision']==c and r['noise_level']==n for r in part)
                counts.append(dict(label=c,noise_level=n,total=total,retained=nret,excluded=total-nret))
        variants={label:old['variants'][key] for label,key in [('raw','raw'),('DT_only','primary')]}
        variants['whole_trial']=dict(removed_trials=len(original_task)-len(part),retained_trials=len(part),
            margins=margins,metrics=metrics,human_curves=hc,pooled_human_curves=pc,counts=dict(by_cell=counts),
            human_DT_s=summary['DT'].reshape(5,k).T.tolist(),
            human_accuracy=summary['accuracy'].reshape(5,k).T.tolist(),
            human_RT_s=summary['RT'].reshape(5,k).T.tolist(),human_confidence=summary['C'].reshape(5,k).T.tolist(),
            minimum_participants_per_image=min(image_counts.values()),
            minimum_trials_per_participant_class_noise_cell=min(cell_counts.values()))
        # Complete omission and the previous DT-only mask must produce identical DT summaries.
        np.testing.assert_allclose(variants['whole_trial']['human_DT_s'],variants['DT_only']['human_DT_s'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(margins['DT'],variants['DT_only']['margins']['DT'],atol=1e-12,rtol=0)
        for arm in ('candidate','reference'):
            np.testing.assert_allclose(metrics[arm]['DT_mean_mae_s'],variants['DT_only']['metrics'][arm]['DT_mean_mae_s'],atol=1e-12,rtol=0)
        tasks[task]=dict(name=old['name'],classes=old['classes'],images=old['images'],
            original_trials=len(original_task),retained_trials=len(part),removed_trials=len(original_task)-len(part),
            model=old['model'],native_curves=old['native_curves'],native_pooled_curves=old['native_pooled_curves'],
            native_condition_source=native_pin,variants=variants)
        print(json.dumps(dict(task=task,removed=len(original_task)-len(part),
            accuracy_error_pp=100*metrics['candidate']['accuracy_mae'],DT_error_ms=1000*metrics['candidate']['DT_mean_mae_s'],
            accuracy_margin_pp=100*margins['accuracy'],DT_margin_ms=1000*margins['DT'])),flush=True)
    save(OUT/'human_human_resamples.json',dict(iterations=200,samples=resamples,protocol=pin(OUT/'protocol.json')))
    save(OUT/'report.json',dict(schema='whole_trial_preprocessing_frozen_native_comparison_v1',
        protocol=pin(OUT/'protocol.json'),code=pin(__file__),shared_helper=pin(helper),source=pin(source),
        retained_dataset=pin(datafile),prior_comparison=pin(PREVIOUS/'comparison.json'),
        fixed_exclusion_source=pin(PREVIOUS/'thresholds.json'),
        source_observations=25200,retained_observations=25109,whole_trial_exclusions=91,
        prior_primary_dataset_unchanged=True,adopted_as_primary=False,source_files_modified=False,
        measured_values_of_retained_trials_changed=0,model_parameters_inputs_decisions_DT_offsets_unchanged=True,
        native_simulations=0,new_model_fits=0,new_confidence_calibrations=0,
        human_human_resamples=pin(OUT/'human_human_resamples.json'),tasks=tasks,
        elapsed_seconds=time.perf_counter()-started,process_seconds=time.process_time()-cpu,
        interpretation=protocol['interpretation']))
    save(OUT/'dataset_manifest.json',dict(schema='whole_trial_retained_human_dataset_v1',
        data=pin(datafile),source=pin(source),protocol=pin(OUT/'protocol.json'),
        excluded_ids_private=pin(OUT/'excluded_trials_private.json'),report=pin(OUT/'report.json'),
        rows=25109,rows_by_task=protocol['expected_task_rows'],
        scope='Explicit whole-trial sensitivity branch; original raw and DT-only branches preserved',
        old_optimizer_targets_must_not_be_mixed=True))
    print(OUT/'report.json',flush=True)

if __name__=='__main__':main()
