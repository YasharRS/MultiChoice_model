"""Materialize user-selected DT whole-trial removal plus frozen Roshan C mask."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
BASE=Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')
sys.path.insert(0,str(BASE/'Multichoice_goal38_restart'))
from behavioral.research import pooled_protocol as pp


def read(path):return json.loads(Path(path).read_bytes())
def pin(path):
    path=Path(path)
    with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path.resolve()),sha256=sha,bytes=path.stat().st_size)
def checked(record):
    if pin(record['path'])['sha256']!=record['sha256']:raise ValueError('Changed input: '+record['path'])
    return Path(record['path'])
def save(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def add_flag(old,new):
    return old+'|'+new if old else new


def confidence_draws(grid,seed):
    rng=np.random.default_rng(seed);values=[]
    for _ in range(200):
        source_draws=[rng.integers(len(s),size=36) for s in grid['sources']]
        people_a=rng.integers(20,size=20);people_b=rng.integers(20,size=20)
        arms=[]
        for people in (people_a,people_b):
            means=[]
            for cube,sources in zip(grid['arrays'],source_draws):
                selected=cube[people[:,None],sources[None,:],:,3]
                means.append(np.nanmean(np.nanmean(selected,axis=1),axis=0))
            arms.append(np.stack(means))
        if not all(np.isfinite(a).all() for a in arms):raise ValueError('Insufficient C support in registered bootstrap')
        values.append(float(np.mean(np.abs(arms[0]-arms[1]))))
    return max(pp.FLOORS['C'],float(np.quantile(values,.95))),values


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input-root',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();out=args.output;root=args.input_root
    if (out/'dataset_manifest.json').exists() or any((out/'data').glob('*.csv')):
        raise FileExistsError('Use fresh output;never overwrite behavioral evidence')
    protocol=read(out/'protocol.json');protocol_ref=pin(out/'protocol.json')
    six_path=root/'human_preprocessing_six_methods_20261118_01/report.json';six=read(six_path)
    review_path=six_path.parent/'independent_review.json';review=read(review_path)
    if review['status']!='passed' or review['report_sha256']!=pin(six_path)['sha256']:
        raise ValueError('Need sealed six-method analysis')
    three=read(checked(six['threeway_report']))
    masks_receipt=read(checked(three['mask_freeze_receipt']))
    masks_path=checked(masks_receipt['private_masks']);masks=read(masks_path)
    source=checked(six['source'])
    if pin(source)['sha256']!=protocol['source_sha256']:raise ValueError('Unexpected canonical source')
    with source.open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;original=list(reader)
    if len(original)!=25200 or len({r['trial_id'] for r in original})!=25200:raise ValueError('Wrong source support')
    new_fields=['DT3_C1_policy_id','C_screen_Roshan_image','raw_valid_C','raw_valid_joint']
    if set(new_fields)&set(fields):raise ValueError('Source is already transformed')
    private={};selected={}
    for task,old in six['tasks'].items():
        dt=set(masks['tasks'][task]['reasons']['DT_extreme_slow'])
        images=set(masks['tasks'][task]['roshan_excluded_image_indices'])
        selected[task]=(dt,images)
        private[task]=dict(removed_DT_trial_ids=sorted(dt),C_screened_image_indices=sorted(images))
    save(out/'selected_masks_private.json',dict(source=pin(source),protocol=protocol_ref,
        original_mask_source=pin(masks_path),tasks=private,new_thresholds=0,new_variance_rankings=0))
    save(out/'mask_receipt.json',dict(source=pin(source),protocol=protocol_ref,
        private=pin(out/'selected_masks_private.json'),original_mask_source=pin(masks_path),
        frozen_DT_and_C_masks_reused=True))
    output_refs={};targets={};draws={};task_receipts={}
    allowed_changes={'valid_C','valid_joint','preprocess_flags','preprocess_reasons','preprocess_record_role'}
    data_folder=out/'data';data_folder.mkdir(exist_ok=True)
    for task,old in six['tasks'].items():
        raw=[r for r in original if r['task']==task];dt,images=selected[task]
        retained=[r for r in raw if r['trial_id'] not in dt]
        if len(retained)!=protocol['expected_retained_rows'][task]:raise ValueError('Wrong DT removal')
        expected=[]
        for original_row in retained:
            row=dict(original_row);screen=int(row['vision_sample_index']) in images
            row['raw_valid_C']=row['valid_C'];row['raw_valid_joint']=row['valid_joint']
            row['C_screen_Roshan_image']=str(screen)
            row['DT3_C1_policy_id']='DT3_C1_20261118_'+protocol_ref['sha256'][:12]
            row['valid_C']=str(row['raw_valid_C']=='True' and not screen)
            row['valid_joint']=str(row['raw_valid_joint']=='True' and row['valid_C']=='True')
            row['preprocess_flags']=add_flag(row['preprocess_flags'],'user_selected_DT3_C1_20261118')
            if screen:
                row['preprocess_flags']=add_flag(row['preprocess_flags'],'fixed_Roshan_image_C_mask_only')
                row['preprocess_reasons']=add_flag(row['preprocess_reasons'],'high_between_person_C_variance_image_not_recording_error')
            row['preprocess_record_role']='user_selected_DT3_C1_processed'
            expected.append(row)
        filename=data_folder/f'behavioral_{task}_DT3_C1.csv'
        with filename.open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields+new_fields);writer.writeheader();writer.writerows(expected)
        with filename.open(encoding='utf-8',newline='') as stream:actual=list(csv.DictReader(stream))
        if actual!=expected:raise ValueError('CSV export changed prepared records')
        if any(a[f]!=b[f] for a,b in zip(actual,retained) for f in fields if f not in allowed_changes):
            raise ValueError('An original retained measurement or identity changed')
        output_refs[task]=pin(filename)
        part=pp.read_rows(filename);k=len(old['classes']);grid=pp.make_grid(part,k);summary=pp.grid_summary(grid)
        dt_case=old['methods']['3']
        for field in ('accuracy','DT','RT'):
            np.testing.assert_allclose(summary[field].reshape(5,k).T,dt_case['human'][field],atol=1e-12,rtol=0)
        limits=dict(dt_case['margins']);limits['C'],draws[task]=confidence_draws(grid,3003475188 if k==3 else 3791137992)
        c_count=sum(r['valid_C'] for r in part)
        c_images={int(r['vision_sample_index']) for r in part if r['valid_C']}
        image_counts=Counter(int(r['vision_sample_index']) for r in part)
        if c_count!=protocol['expected_valid_C_rows'][task]:raise ValueError('Wrong combined C count')
        if sum(r['C_screen_Roshan_image']=='True' for r in part)!=protocol['expected_C_masked_retained_rows'][task]:
            raise ValueError('Wrong C mask overlap')
        if len(grid['subjects'])!=20 or len(image_counts)!=(540 if k==3 else 720):raise ValueError('Lost participant/image')
        overlap=sum(r['trial_id'] in dt and int(r['vision_sample_index']) in images for r in raw)
        targets[task]=dict(classes=old['classes'],noise_levels=list(pp.NOISES),
            choice_matrix=summary['matrix'].tolist(),human={f:summary[f].reshape(5,k).T.tolist() for f in ('accuracy','DT','RT','C')},
            margins=limits,source_dataset=output_refs[task],C_valid_images=len(c_images),
            confidence_comparison_requires_matching_frozen_native_image_mask=True,
            native_C_model_mask_source=pin(masks_path))
        task_receipts[task]=dict(source_rows=len(raw),removed_whole_DT_trials=len(dt),retained_rows=len(part),
            source_Roshan_C_images=len(images),DT_and_C_mask_overlap_rows=overlap,
            C_masked_retained_rows=len(part)-c_count,valid_C_rows=c_count,
            valid_choice_rows=sum(r['valid_choice'] for r in part),valid_DT_rows=sum(r['valid_DT'] for r in part),
            valid_RT_rows=sum(r['valid_RT'] for r in part),participants=len(grid['subjects']),
            images_choice_DT_RT=len(image_counts),images_C=len(c_images),minimum_rows_per_presented_image=min(image_counts.values()),
            all_retained_measured_values_and_original_order_preserved=True,
            valid_joint_consistent_with_selected_C_mask=all(r['valid_joint']==r['valid_C'] for r in actual),
            local_file=output_refs[task])
        print(json.dumps(dict(task=task,retained=len(part),C_valid=c_count,C_images=len(c_images))),flush=True)
    if pin(source)['sha256']!=protocol['source_sha256']:raise ValueError('Canonical source modified')
    save(out/'C_human_human_resamples.json',dict(iterations=200,samples=draws,masks_fixed=True,
        only_confidence_recomputed=True,other_margins_reused_from_DT_method3=True))
    save(out/'targets.json',dict(schema='combined_DT3_C1_pooled_targets_v1',source_protocol=protocol_ref,tasks=targets,
        confidence_resamples=pin(out/'C_human_human_resamples.json'),new_observer_fits=0))
    save(out/'dataset_manifest.json',dict(schema='user_selected_behavioral_DT3_C1_datasets_v1',
        protocol=protocol_ref,code=pin(__file__),source=pin(source),six_method_report=pin(six_path),six_method_review=pin(review_path),
        mask_receipt=pin(out/'mask_receipt.json'),datasets=output_refs,tasks=task_receipts,targets=pin(out/'targets.json'),
        retained_observations=sum(t['retained_rows'] for t in task_receipts.values()),
        valid_C_observations=sum(t['valid_C_rows'] for t in task_receipts.values()),
        original_observations=25200,original_values_changed=0,source_overwritten=False,
        user_selected_combined_policy=True,retrospective_selection=True,new_thresholds=0,new_variance_rankings=0,
        new_native_runs=0,new_model_fits=0,new_observer_fits=0,
        primary_dataset_policy_for_next_fit='User-selected DT3+C1;old raw and sensitivity datasets remain immutable',
        fitting_handoff=dict(new_objective_registration_required=True,do_not_mix_old_target_scores=True,
            endpoint_aware_loader_required=True,confidence_uses_matching_native_image_mask=True,
            old_optimization_costs_and_failed_guards_preserved=True,fitting_started=False)))
    print(out/'dataset_manifest.json',flush=True)


if __name__=='__main__':main()
