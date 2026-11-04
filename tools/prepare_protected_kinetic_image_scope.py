"""Freeze paired ownTRAIN image/seed/slot support before new kinetic scores exist.

No human outcomes, new neural paths, fitting or remote submissions are produced.
Historical mapping aliases are resolved from the bound input capsule, never
silently rewritten in the original endpoints.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import BASE,REG,read,bind,sha
from tools.kaggle_parallel_vision import write_json

OLD3='20261031t201300z-incumbent-wang-20261103t103824z'
OLD4='20261031t201300z-current-r10-20261101t213001z'


def support(rows,indices,train_ids,task):
    projected=[];seen=set();per_image=defaultdict(set);per_source=defaultdict(set);metadata=defaultdict(set)
    for row in rows:
        if row.get('split')!='test_noisy' or row.get('index') not in indices or row.get('repeat') not in (0,1,2):continue
        key=row['index'],row['repeat']
        if key in seen or row['source_id'] not in train_ids or row['task']!=task:
            raise ValueError('Duplicate/held/foreign source entered paired ownTRAIN support')
        physical=row['physical_native_path']
        if (row['slot']!=row['expected_slot'] or row['native_seed']!=2026110201 or not 0<=row['slot']<20
            or physical['slot']!=row['slot'] or physical['seed']!=row['native_seed'] or physical['version']!=1):
            raise ValueError('Original physical slot/seed changed')
        seen.add(key);per_image[row['index']].add(row['slot']);per_source[row['source_id']].add(row['noise_level'])
        metadata[row['index']].add((row['source_id'],row['label'],row['noise_level']))
        projected.append({n:row[n] for n in ('index','repeat','source_id','label','noise_level','slot','expected_slot','native_seed','physical_native_path')})
    if (seen!={(i,r) for i in indices for r in (0,1,2)} or any(len(v)!=3 for v in per_image.values())
        or any(v!={.68,.74,.8,.86,.92} for v in per_source.values()) or any(len(v)!=1 for v in metadata.values())):
        raise ValueError('Complete pairedR3/distinctslots/allfivenoises required')
    return sorted(projected,key=lambda r:(r['repeat'],r['index']))


def prepare(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each prospective scope record')
    reg=read(REG);w=ROOT.parent/'work';p=w/'pooled_human_fit_20261101/protocol_01.json';protocol=read(p)
    old3=read(ROOT/'dist/kaggle_parallel_vision'/OLD3/'jobs_manifest.json')['jobs'][0]
    old4=next(j for j in read(ROOT/'dist/kaggle_parallel_vision'/OLD4/'jobs_manifest.json')['jobs'] if j['job']=='wang-r10-4c-s0')
    k4design=ROOT/'research/NATIVE_IMAGE_PARAMETER_AND_RECURRENCE_STUDY_20261104_v30_r02.json'
    specs={
        '3class':(old3,old3['native_plan']['coverage']['image_indices'],w/'kaggle_parallel_vision'/OLD3/'verified_03/incumbent-K3-source0-baseline_endpoints.jsonl'),
        '4class':(old4,read(k4design)['jobs']['wang-prec1p5-4c']['image_indices'],w/'kaggle_parallel_vision'/OLD4/'verified_01/4class_endpoints.jsonl')}
    result=dict(schema='prospective_exact_protected_kinetic_paired_image_scope_v30',status='frozen_before_new_native_image_results',
        registration=bind(REG),protocol=bind(p),K4_previous_support_design=bind(k4design),tasks={},
        source0_only=True,human_outcomes_read=False,new_native_image_paths=0,new_human_fits=0,new_submissions=0,
        nominal_qualification_required_before_any_image_submission=True,human_fit_accepted=False,goal_complete=False)
    for task,(job,indices,endpoints) in specs.items():
        expected=reg['exact_heads'][task];origin=Path(job['evidence_origin_manifest']);capsule=read(origin)
        case=capsule['contexts']['source_0'] if task=='3class' else capsule['cases']['causal-kernel']
        if case['mapping_sha256']!=expected:raise ValueError('Wrong protected head; alternateK3head is a separate history')
        if (task=='3class' and (not case['independently_TRAIN_gate_qualified'] or case['held_responses_used_for_learning'])):
            raise ValueError('Exact independently qualified humanTRAIN head required')
        rows=[]
        with endpoints.open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if task=='3class' and row['candidate']!='incumbent-K3-source0-baseline':continue
                rows.append(row)
        partition=protocol['tasks'][task]['folds']['source'][0]
        projected=support(rows,set(indices),set(partition['train_ids']),task)
        label_counts=Counter(r['label'] for r in projected)
        if set(label_counts)!=set(range(int(task[0]))):raise ValueError('Every original task class required')
        settings={json.dumps(r['setting'],sort_keys=True) for r in rows if r['index'] in indices and r['repeat'] in (0,1,2)}
        if len(settings)!=1:raise ValueError('Only one cached reference identity per task')
        setting=json.loads(next(iter(settings)));frozen=reg['frozen_inputs'][task]
        if setting['gain']!=frozen['gain'] or setting['contrast']!=frozen['contrast'] or setting['window_ms']!=1000.:
            raise ValueError('Protected input/clock changed')
        for row in rows:
            if row['index'] in indices and row['repeat'] in (0,1,2):
                if (row['threshold_hz']!=20 or row['readout_gate_fraction']!=frozen['gate_fraction']
                    or row['readout_dwell_ms']!=50 or row['readout_margin_hz']!=0):raise ValueError('Protected readout changed')
        result['tasks'][task]=dict(actual_output_head_sha256=expected,legacy_setting_mapping_sha256=setting['mapping_sha256'],
            legacy_alias_resolved_by_exact_submitted_capsule=True,original_capsule=bind(origin),cached_reference_endpoints=bind(endpoints),
            cached_native_bank=bind(endpoints.parent/'comparison.json'),reference_setting_preserved=setting,source0_partition=partition,
            image_indices=sorted(indices),source_count=len({r['source_id'] for r in projected}),noisy_images=len(indices),
            paired_actual_R3_paths=len(projected),class_path_counts=dict(label_counts),paired_paths=projected,
            equal_sample_count_per_class=len(set(label_counts.values()))==1,
            scoring='Original protocol class/noise-balanced endpoints, never pooled unequal-row accuracy. Cached K3 has10/9/8sources; preserve support and pairedstreams without outcome-based resampling.',
            eligible_point_ids=[q['id'] for q in reg['points'] if q['task']==task],
            new_point_must_keep_raw_input_and_readout=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=prepare(a.output);print(json.dumps({t:dict(images=v['noisy_images'],R3=v['paired_actual_R3_paths']) for t,v in r['tasks'].items()}))
