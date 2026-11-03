"""Separate native replay proof and ownTRAIN vector/scalar choice comparison."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import apply_policy,require_row_policy
from behavioral.research.pooled_observation import make_target
from decision.readout import causal_rates
from tools.calibrate_time_scale_control_readout import bind,bound
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.fit_pooled_observation import read_native
from tools.screen_time_scale_choices import context_inputs,stream_map,GUARDS
from tools.propose_wang_bo_contexts import metrics
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics,independent_train
from tools.kaggle_parallel_vision import write_json


def verify_replay(replay_path,output):
    replay_path,output=Path(replay_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent replay proof')
    tick,cpu=time.monotonic(),time.process_time();data=bound(bind(replay_path));reg=bound(data['registration'])
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered replay source changed')
    control_proof=bound(data['control_TRAIN_review']);selection=bound(data['control_selection'])
    if control_proof['status']!='verified' or control_proof['selection']!=data['control_selection']:
        raise ValueError('Independent neural-control-only selection required')
    control_reg=bound(selection['registration']);physical=bound(control_reg['native_bank'])
    manifest=bound(control_reg['jobs']);state=bound(control_reg['terminal_state'])
    if physical['status']!='verified':raise ValueError('Full underlying physical bank required')
    root=Path(control_reg['terminal_state']['path']).parent;checked=[]
    expected={c['new_model_id'] for c in selection['cases'] if c['selected_threshold_hz'] is not None}
    if len(data['candidates'])!=len(expected) or {c['candidate']['id'] for c in data['candidates']}!=expected:
        raise ValueError('Only neural-control-qualified combinations may be replayed')
    for case in data['candidates']:
        chosen=next(c for c in selection['cases'] if c['new_model_id']==case['candidate']['id'])
        if case['decision_readout']!=chosen['selected_policy']:raise ValueError('Frozen neural-only policy changed')
        original=next(c for c in physical['candidates'] if c['candidate']==case['underlying_candidate'])
        if case['candidate']!=dict(original['candidate'],id=chosen['new_model_id']):raise ValueError('Head, rates or circuit changed')
        if bind(case['endpoint_path'])['sha256']!=case['endpoint_sha256']:raise ValueError('Derived endpoint changed')
        old={ (r['index'],r['repeat']):r for r in read_native(original['endpoint_path']) }
        rows=read_native(case['endpoint_path']);lookup={(r['index'],r['repeat']):r for r in rows}
        if len(rows)!=405 or len(lookup)!=405 or set(lookup)!=set(old):raise ValueError('Exactly the same actualR3 paths required')
        job=next(j for j in manifest['jobs'] if original['candidate'] in j['native_plan']['candidates'])
        inv=WindowsArtifactInventory(root/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],root)
        seen=set()
        for batch in job['native_plan']['batches']:
            if batch['setting']!=original['candidate'] or batch['phase']!='qualified_head_intrinsic_time_scale_TRAIN_R3_images':continue
            with np.load(inv.get(f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"),allow_pickle=False) as a:
                values=apply_policy(causal_rates(a['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50.),a['time_ms'],case['decision_readout'],window_ms=1000.)
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=item['index'],item['repeat'];actual=lookup[key];before=old[key]
                expected_row=dict(choice=int(values['choice'][slot]),tie=bool(values['tie'][slot]),timeout=bool(values['timeout'][slot]),
                    L_s=float(values['neural_latency_ms'][slot]/1000) if np.isfinite(values['neural_latency_ms'][slot]) else None,
                    gap_hz=float(values['confidence_rate_gap_hz'][slot]) if np.isfinite(values['confidence_rate_gap_hz'][slot]) else None)
                if any(actual[k]!=v for k,v in expected_row.items()):raise ValueError('Independent raw-spike policy replay differs')
                require_row_policy(actual,case['decision_readout'])
                if any(actual[k]!=before[k] for k in ('index','repeat','slot','source_id','noise_level','label','native_seed','physical_native_path','input_mean_hz')):
                    raise ValueError('Input, physical path or stimulus alignment changed')
                if actual['underlying_native_candidate_id']!=original['candidate']['id']:raise ValueError('Original neural identity lost')
                seen.add(key)
        if seen!=set(old):raise ValueError('Incomplete independent replay')
        checked.append(dict(candidate_id=case['candidate']['id'],native_paths_reused=405,decision_readout=case['decision_readout'],status='verified'))
    result=dict(schema='independent_control_calibrated_native_replay_v29',status='verified',replay=bind(replay_path),
        control_TRAIN_review=data['control_TRAIN_review'],checked=checked,new_native_paths=0,
        raw_human_outcomes_read=False,new_observer_fits=0,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


def compare(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific comparison')
    tick,cpu=time.monotonic(),time.process_time();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Prospective comparison source changed')
    data=bound(reg['replay']);replay_proof=bound(reg['replay_TRAIN_review'])
    if replay_proof['status']!='verified' or replay_proof['replay']!=reg['replay']:
        raise ValueError('Independent full-native replay must precede human choice scoring')
    base,jobs,fold,train,reference,ref,streams=context_inputs(reg['base_context_registration']['path'])
    # Independent outcome parsing and grouping, separate from the producer's
    # context/target construction, using only original source0 TRAIN rows.
    protocol=bound(base['protocol']);full=independent_train(protocol['dataset']['trials_path'],fold)
    sources={r['source_id'] for r in ref};independent_rows=[r for r in full if r['source_id'] in sources]
    if len(train)!=len(independent_rows) or len(train)!=2700:raise ValueError('Original pilot membership changed')
    target=make_target(train,3,norms=fold['norms']);human=response_counts(independent_rows,True)
    def replay_metrics(rows):
        vector=metrics(rows,3,target.matrix);scalar=scalar_metrics(human,response_counts(rows,False))
        if any(abs(vector[k]-scalar[k])>1e-12 for k in GUARDS):raise ValueError('Independent choice metrics disagree')
        return scalar
    reference_metrics=replay_metrics(ref);cases=[]
    for entry in data['candidates']:
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Derived native paths changed')
        rows=read_native(entry['endpoint_path'])
        if stream_map(rows,reference['image_indices'])!=streams:raise ValueError('Actual streams/source/noise pairing changed')
        if any(entry['candidate'][k]!=reference['candidate'][k] for k in ('gain','contrast','window_ms','mapping_sha256','evidence_case')):
            raise ValueError('The qualified input changed')
        measured=replay_metrics(rows);difference={k:measured[k]-reference_metrics[k] for k in GUARDS}
        guards={k:difference[k]<=1e-12 for k in GUARDS}
        controls=entry['readout_eligible'] and reference['readout_eligible']
        cases.append(dict(candidate=entry['candidate'],decision_readout=entry['decision_readout'],
            candidate_endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']),reference_endpoint=bind(reference['endpoint_path']),
            reference_metrics=reference_metrics,candidate_metrics=measured,differences=difference,choice_guards=guards,
            native_controls_eligible=controls,eligible_for_matched_TRAIN_observer_calibration=controls and all(guards.values()),
            image_indices=reference['image_indices'],human_TRAIN_rows=2700,original_ownTRAIN_signature=fold['train_signature'],
            original_human_human_margins=fold['human_human_margins'],native_paths_reused=405,new_native_paths=0))
    result=dict(schema='neural_control_selected_time_scale_ownTRAIN_choice_comparison_v29',status='independent_scalar_and_vector_verified',
        registration=bind(registration),replay=reg['replay'],replay_TRAIN_review=reg['replay_TRAIN_review'],cases=cases,
        candidates_passing_choiceguards=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in cases),
        readout_selection_used_no_human_outcomes=True,new_observer_fits=0,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('replay-review','choice'),required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=verify_replay(a.input,a.output) if a.mode=='replay-review' else compare(a.input,a.output)
    print(json.dumps(dict(status=v['status'],eligible=v.get('candidates_passing_choiceguards'))))
