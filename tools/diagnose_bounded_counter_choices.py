"""Original own-TRAIN choices: protected-H native R3 versus its simpler counters.

This reports all twelve predeclared controls, without selecting/calibrating one.
New coupling counters wait for their own measured native arms for added value.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_observation import make_target
from tools.screen_native_aware_choices import bind,bound,context_inputs,GUARDS
from tools.review_native_aware_choices import response_counts,scalar_metrics
from tools.fit_pooled_observation import read_native
from tools.propose_wang_bo_contexts import metrics
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
REG=ROOT/'research/BOUNDED_H_COUNTER_CHOICE_DIAGNOSTIC_20261103_v29.json'


def register():
    if REG.exists():
        raise FileExistsError('Preserve prospective diagnostic registration')
    value=dict(schema='prospective_H_counter_choice_diagnostic_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        choice_registration=bind(ROOT/'research/NATIVE_AWARE_CHOICE_REVIEW_20261103_v29.json'),
        counter_bank=bind(BASE/'bounded_coupling_counter_01/manifest.json'),
        counter_scalar_review=bind(BASE/'bounded_coupling_counter_review_01.json'),
        source_sha256={n:sha(ROOT/n) for n in ('tools/diagnose_bounded_counter_choices.py',
            'tools/screen_native_aware_choices.py','tools/review_native_aware_choices.py')},
        scope='Only the source_0 protected H baseline: same 135 images/2700 human ownTRAIN rows, 405 actual native paths versus 12 already scalar-verified independent counters. Do not yet compare the new couplings to an unmeasured native arm.',
        questions='Do raw same-input independent counters lessen the measured choice mismatch? Report all fixed models/failed gates. No hypothesis, setting or reporter selected from held scores.',
        choice_guards=list(GUARDS),nonworse_tolerance=1e-12,
        interpretation='Raw choices only, neither equal-tuned human-fit comparison nor evidence that Wang recurrence is necessary. CPU and CUDA randomness are not claimed identical.',
        new_human_parameter_fits=0,observer_calibration=False,winner_selection=False,held_evaluation_performed=False,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(REG,value)
    return value


def run(output):
    start,cpu=time.monotonic(),time.process_time();output=Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve the original diagnostic')
    reg=read(REG)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered diagnostic source changed')
    review=bound(reg['counter_scalar_review']);bank=bound(reg['counter_bank'])
    if review['status'] != 'verified' or review['bank'] != reg['counter_bank'] or review['actual_counter_paths_replayed'] != 14580:
        raise ValueError('Every counter path must be independently scalar verified')
    _,_,fold,train,reference,native,physical=context_inputs(reg['choice_registration']['path'])
    if bind(reg['choice_registration']['path']) != reg['choice_registration']:
        raise ValueError('The original ownTRAIN scope changed')
    human=response_counts(train,True)
    target=make_target(train,3,norms=fold['norms'])
    def checked(rows):
        scalar=scalar_metrics(human,response_counts(rows,False))
        vector=metrics(rows,3,target.matrix)
        if any(abs(scalar[n]-vector[n]) > 1e-12 for n in GUARDS):
            raise ValueError('Independent choice pooling and scalar metric disagree')
        return scalar
    original=checked(native);cases=[]
    for entry in bank['entries']:
        if entry['evidence_case'] != 'source_0':
            continue
        if bind(entry['endpoint']['path']) != entry['endpoint']:
            raise ValueError('Verified counter endpoint changed')
        rows=read_native(entry['endpoint']['path'])
        if len(rows) != 405 or len({(r['index'],r['repeat']) for r in rows}) != 405:
            raise ValueError('Incomplete actual counter support')
        for row in rows:
            key=row['index'],row['repeat']
            if key not in physical or tuple(row[n] for n in ('slot','source_id','label','noise_level')) != physical[key][:4]:
                raise ValueError('Native/counter input alignment differs')
        value=checked(rows);delta={n:value[n]-original[n] for n in GUARDS};guards={n:delta[n] <= 1e-12 for n in GUARDS}
        cases.append(dict(point=entry['point'],endpoint=entry['endpoint'],raw_choice_metrics=value,
                          differences_from_actual_H_native_R3=delta,original_nonworse_guards=guards,
                          all_five_raw_guards_pass=all(guards.values()),is_full_Wang=False))
    if len(cases) != 12:
        raise ValueError('All twelve prospective H counter models must remain')
    result=dict(schema='H_native_vs_counter_ownTRAIN_raw_choice_diagnostic_v29',status='scalar_and_vector_replayed',
        registration=bind(REG),native_reference_endpoint=bind(reference['endpoint_path']),human_TRAIN_rows=len(train),
        native_reference_paths=405,original_H_native_metrics=original,cases=cases,
        raw_counter_models_passing_guards=sum(c['all_five_raw_guards_pass'] for c in cases),
        new_coupling_human_choices_evaluated=False,observer_fits=0,selected_counter=None,
        unequal_tuning_not_a_final_added_value_comparison=True,held_evaluation_performed=False,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(output,result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args()
    if not args.register and args.output is None:
        p.error('--output is required')
    value=register() if args.register else run(args.output)
    print(json.dumps({n:value[n] for n in ('schema','status','raw_counter_models_passing_guards') if n in value}))
