"""One qualified actual-Wang ownTRAIN reporter; matched reference reused exactly."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.human_native_comparison import training_rows
from behavioral.research.wang_bo_observation import calibrate
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Bound ownTRAIN input changed')
    return read(s['path'])


def inputs(reg):
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered single-attempt source changed')
    screen=bound(reg['choice_screen']);seal=bound(reg['choice_TRAIN_review'])
    if seal['status']!='verified' or seal['producer_report']!=reg['choice_screen']:raise ValueError('Independent choice screen first')
    rows=[c for c in screen['cases'] if c['eligible_for_matched_TRAIN_observer_calibration']]
    if len(rows)!=1 or rows[0]['task']!='4class' or rows[0]['context']!='source_0':raise ValueError('Only the one qualified K4 source0 point may fit')
    case=rows[0]
    if not next(c for c in seal['checked'] if c['task']=='4class')['eligible_for_matched_TRAIN_observer_calibration']:raise ValueError('Unqualified candidate')
    if case['candidate_endpoint']!=reg['candidate_endpoint'] or case['reference_endpoint']!=reg['reference_endpoint']:raise ValueError('Foreign native identity')
    protocol=checked_protocol(reg['protocol']['path'])
    if bind(reg['protocol']['path'])!=reg['protocol']:raise ValueError('Original protocol changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class']
    full=training_rows(humans,fold,'source');train=[r for r in full if r['source_id'] in set(case['pilot_source_ids'])]
    if training_signature(train)!=case['pilot_TRAIN_signature'] or fold['train_signature']!=case['original_ownTRAIN_signature']:raise ValueError('Original pilot membership changed')
    model=bound(reg['reference_observer']);old_review=bound(reg['reference_observer_TRAIN_review'])
    if old_review['status']!='verified' or not any(c.get('TRAIN_result')==reg['reference_observer'] for c in old_review['checked']):raise ValueError('Reference lacks independent TRAIN seal')
    if model['pilot_TRAIN_signature']!=case['pilot_TRAIN_signature'] or model['native_paths']!=510:raise ValueError('R1/fullTRAIN cannot substitute for pilotR3 baseline')
    native={}
    for arm in ('reference','candidate'):
        s=reg[arm+'_endpoint']
        if sha(s['path'])!=s['sha256']:raise ValueError('Native actual endpoints changed')
        native[arm]=[r for r in read_native(s['path']) if r['index'] in set(case['image_indices']) and r['repeat'] in (0,1,2)]
        if len(native[arm])!=510:raise ValueError('Complete actual native R3 first')
    return case,fold,train,native,model


def run(registration,output):
    tick,cpu=time.monotonic(),time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('An active/terminal fit must never be duplicated')
    reg=read(registration);case,fold,train,native,reference=inputs(reg);output.mkdir(parents=True)
    controller=dict(status='running_TRAIN_only',pid=os.getpid(),registration=bind(registration),phase='one_actual_K4_source0_reporter',
        started_at=datetime.now(timezone.utc).isoformat(),held_evaluation_performed=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'controller.json',controller)
    def progress(value):
        if time.monotonic()-tick>reg['operational_watchdog_seconds']:raise TimeoutError('Reporting progress watchdog; preserve failed attempt')
        write_json(output/'progress.json',dict(value,task='4class',context='source_0',elapsed_seconds=time.monotonic()-tick))
        print('OWNTRAIN_NATIVE_REPORTER '+json.dumps(value),flush=True)
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        fitted=calibrate(train,native['candidate'],4,fold,output/'candidate',limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['maximum_evaluations'],progress=progress)
    result=dict(schema='single_owned_actual_native_Wang_reporter_TRAIN_result_v29',status=fitted['status'],registration=bind(registration),
        candidate=case['candidate'],task='4class',context='source_0',original_ownTRAIN_signature=case['original_ownTRAIN_signature'],
        pilot_TRAIN_signature=case['pilot_TRAIN_signature'],human_TRAIN_rows=len(train),native_paths_per_arm=510,
        reference_observer=reg['reference_observer'],reference_reused_byte_exactly=True,candidate_observer=bind(output/'candidate/TRAIN_result.json'),
        reference_v29_objective=reference['v29_objective'],candidate_v29_objective=fitted.get('v29_objective'),
        independent_TRAIN_review_pending=True,held_evaluation_performed=False,whole_pipeline_or_final_R10_promotion=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'result.json',result);controller.update(status='TRAIN_attempt_terminal',result=bind(output/'result.json'),independent_TRAIN_review_pending=True)
    write_json(output/'controller.json',controller);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],new_reporter_fits=1,held_evaluation=False)))
