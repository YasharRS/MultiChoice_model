"""One preregistered new-head ungated control, using the same native spikes."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
import argparse,json,time
from pathlib import Path
from datetime import datetime,timezone
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_observation import make_target
from tools.screen_native_aware_choices_repair01 import bind,bound,context_inputs,GUARDS
from tools.fit_pooled_observation import read_native
from tools.propose_wang_bo_contexts import metrics
from tools.review_native_aware_choices import response_counts,scalar_metrics
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
REG=ROOT/'research/BOUNDED_NEW_HEAD_UNGATED_CHOICE_20261103_v29.json'


def register():
    if REG.exists():raise FileExistsError('Preserve this prospective control')
    reg=dict(schema='prospective_new_bounded_head_ungated_choice_control_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        choice_registration=bind(ROOT/'research/NATIVE_AWARE_CHOICE_REVIEW_20261103_v29_repair01.json'),
        cached_profile=bind(BASE/'bounded_native_readout_profile_01/report.json'),
        source_sha256={n:sha(ROOT/n) for n in ('tools/check_bounded_gate_choice.py','tools/profile_bounded_native_readout.py',
            'tools/screen_native_aware_choices_repair01.py','tools/review_native_aware_choices.py','tools/propose_wang_bo_contexts.py')},
        model='Same qualified positive coupling/full native Wang; change only availability.25 to0, threshold20Hz/dwell50ms/clock unchanged.',
        rationale='Current new-head raw latencies cluster at imposed300ms gate+dwell floor; removing availability reveals noise-dependent native first passages. This is a single mechanistic control on a different new head, not a repeat of closed old-H gate searches.',
        scope='Same135ownTRAINimages/2700humanrows/405actualR3paths. First check unchanged five nonworse choice/control gates vs locked new-head readout. No new neuron simulation or neural repetition.',
        choice_guards=list(GUARDS),nonworse_tolerance=1e-12,
        observer_policy='Only if all guards and nominal controls pass, register the same matched time/M1 family. Reuse the already sealed same-support positive-head baseline calibration byte-exactly; no calibrating away failed choices.',
        new_neural_paths=0,extra_independent_repetitions=0,new_fits=0,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(REG,reg);return reg


def run(output):
    output=Path(output).resolve();start,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('No unchanged-control retry')
    reg=read(REG)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered control source changed')
    profile=bound(reg['cached_profile'])
    if profile['status']!='locked_policy_replayed_counterfactual_diagnostic':raise ValueError('Exact locked-policy replay first')
    _,_,fold,train,_,_,_=context_inputs(reg['choice_registration']['path'])
    target=make_target(train,3,norms=fold['norms']);human=response_counts(train,True);values={};paths={}
    for name in ('locked_gate25','diagnostic_gate0'):
        entry=profile['readouts'][name];endpoint=entry['endpoint']
        if bind(endpoint['path'])!=endpoint:raise ValueError('Cached readout endpoints changed')
        rows=read_native(endpoint['path'])
        if len(rows)!=405 or len({(r['index'],r['repeat']) for r in rows})!=405:raise ValueError('Actual405-path alignment required')
        paths[name]={(r['index'],r['repeat']):(r['source_id'],r['label'],r['noise_level'],r['physical_native_path']) for r in rows}
        scalar=scalar_metrics(human,response_counts(rows,False));vector=metrics(rows,3,target.matrix)
        if any(abs(scalar[n]-vector[n])>1e-12 for n in GUARDS):raise ValueError('Independent metrics disagree')
        controls=entry['nominal_controls'];eligible=controls['background_crossings']<=1 and controls['preferred_control']['eligible']
        values[name]=dict(endpoint=endpoint,policy=entry['policy'],raw_choice_metrics=scalar,nominal_controls_eligible=eligible)
    if paths['locked_gate25']!=paths['diagnostic_gate0']:raise ValueError('Different physical neural paths entered the control')
    a,b=values['locked_gate25']['raw_choice_metrics'],values['diagnostic_gate0']['raw_choice_metrics']
    differences={n:b[n]-a[n] for n in GUARDS};guards={n:differences[n]<=1e-12 for n in GUARDS}
    passed=all(guards.values()) and all(v['nominal_controls_eligible'] for v in values.values())
    result=dict(schema='new_bounded_head_ungated_ownTRAIN_choice_control_v29',status='independent_scalar_and_vector_replayed',
        registration=bind(REG),views=values,differences=differences,original_choice_guards=guards,
        eligible_for_registered_matched_M1_calibration=passed,human_TRAIN_rows=len(train),actual_neural_paths_reused=405,
        new_neural_paths=0,extra_independent_repetitions=0,new_fits=0,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.register and a.output is None:p.error('--output is required')
    v=register() if a.register else run(a.output);print(json.dumps({n:v[n] for n in ('schema','status','eligible_for_registered_matched_M1_calibration') if n in v}))
