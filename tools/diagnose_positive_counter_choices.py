"""Qualified fixed-head Wang versus already generated independent counters.

All twelve controls are reported without selection or reporting-layer fitting.
Four hold sensory rates fixed; eight are predeclared gain/contrast initial points.
This is not a fair complete tuned comparison or a validated recurrence ablation.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_observation import make_target
from tools.screen_time_scale_choices import bind,bound,context_inputs,GUARDS
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.fit_pooled_observation import read_native
from tools.propose_wang_bo_contexts import metrics
from tools.kaggle_parallel_vision import write_json


def run(registration,output):
    start,cpu=time.monotonic(),time.process_time()
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Do not repeat unchanged control analysis')
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Prospective control source changed')
    bank=bound(reg['counter_bank']);review=bound(reg['counter_scalar_review'])
    if (review['status']!='verified' or review['bank']!=reg['counter_bank']
            or review['actual_counter_paths_replayed']!=14580):
        raise ValueError('All existing counter paths need independent scalar validation')
    if bind(reg['choice_registration']['path'])!=reg['choice_registration']:
        raise ValueError('Original ownTRAIN source0 support changed')
    _,_,fold,train,reference,native,physical=context_inputs(reg['choice_registration']['path'])
    if reference['candidate']['mapping_sha256']!=reg['mapping_sha256']:
        raise ValueError('Different fixed head')
    human=response_counts(train,True);target=make_target(train,3,norms=fold['norms'])
    def checked(rows):
        scalar=scalar_metrics(human,response_counts(rows,False));vector=metrics(rows,3,target.matrix)
        if any(abs(scalar[n]-vector[n])>1e-12 for n in GUARDS):
            raise ValueError('Independent scalar/vector grouping or choice metric differs')
        return scalar
    original=checked(native);cases=[]
    for entry in bank['entries']:
        if entry['evidence_case']!='coupling_positive':continue
        if (entry['mapping_sha256']!=reg['mapping_sha256'] or bind(entry['endpoint']['path'])!=entry['endpoint']):
            raise ValueError('Existing control identity/endpoint changed')
        rows=read_native(entry['endpoint']['path'])
        if len(rows)!=405 or len({(r['index'],r['repeat']) for r in rows})!=405:
            raise ValueError('Every actual counter repetition is required')
        for row in rows:
            key=row['index'],row['repeat']
            if key not in physical or tuple(row[n] for n in ('slot','source_id','label','noise_level'))!=physical[key][:4]:
                raise ValueError('Counter/native source/class/noise/slot misalignment')
        value=checked(rows);difference={n:value[n]-original[n] for n in GUARDS}
        guards={n:difference[n]<=1e-12 for n in GUARDS}
        settings=entry['point']['setting']
        matched=(settings['gain']==reference['candidate']['gain'] and settings['contrast']==reference['candidate']['contrast'])
        cases.append(dict(point=entry['point'],endpoint=entry['endpoint'],sensory_gain_and_contrast_match=matched,
            raw_choice_metrics=value,differences_from_actual_positive_native_R3=difference,
            original_nonworse_guards=guards,all_five_raw_guards_pass=all(guards.values()),is_full_Wang=False))
    if len(cases)!=12 or sum(c['sensory_gain_and_contrast_match'] for c in cases)!=4:
        raise ValueError('All eight initial plus four matched-input controls required')
    result=dict(schema='positive_native_vs_predeclared_counters_ownTRAIN_raw_choice_v29',status='independent_scalar_and_vector_replayed',
        registration=bind(registration),native_reference_endpoint=bind(reference['endpoint_path']),
        human_TRAIN_rows=len(train),native_reference_paths=405,original_positive_native_metrics=original,cases=cases,
        raw_counter_models_passing_guards=sum(c['all_five_raw_guards_pass'] for c in cases),
        matched_input_models_passing_guards=sum(c['all_five_raw_guards_pass'] for c in cases if c['sensory_gain_and_contrast_match']),
        observer_fits=0,selected_counter=None,neural_random_numbers_CPU_CUDA_identical=False,
        unequal_tuning_not_a_final_added_value_comparison=True,validated_recurrence_ablation=False,
        held_evaluation_performed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output)
    print(__import__('json').dumps(dict(status=r['status'],passing=r['raw_counter_models_passing_guards'],matched_passing=r['matched_input_models_passing_guards'])))
