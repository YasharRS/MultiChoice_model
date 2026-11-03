"""Decode only neural-control-selected policies from verified full trajectories.

The original fixed20Hz candidate identities and their failures remain intact.
These are new policy identities reusing actual native R3 paths, not new trials.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import apply_policy,row_metadata,require_row_policy
from decision.readout import causal_rates
from tools.calibrate_time_scale_control_readout import bind,bound
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def replay(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every distinct scientific policy replay')
    start,cpu=time.monotonic(),time.process_time();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Prospective readout replay source changed')
    selection=bound(reg['control_selection']);proof=bound(reg['control_TRAIN_review'])
    if proof['status']!='verified' or proof['selection']!=reg['control_selection']:
        raise ValueError('Neural-only selection must be independently frozen first')
    physical_reg=bound(selection['registration']);bank=bound(physical_reg['native_bank'])
    manifest=bound(physical_reg['jobs']);state=bound(physical_reg['terminal_state'])
    root=Path(physical_reg['terminal_state']['path']).parent
    output.mkdir(parents=True);entries=[]
    for chosen in selection['cases']:
        if chosen['selected_threshold_hz'] is None:continue
        checked=next(v for v in proof['checked'] if v['candidate_id']==chosen['original_candidate']['id'])
        if checked['selected_threshold_hz']!=chosen['selected_threshold_hz']:raise ValueError('Control-selected policy changed')
        original=next(v for v in bank['candidates'] if v['candidate']==chosen['original_candidate'])
        old_path=Path(original['endpoint_path'])
        if sha(old_path)!=original['endpoint_sha256']:raise ValueError('Original full-Wang endpoint changed')
        old_rows={(r['index'],r['repeat']):r for r in read_native(old_path)}
        job=next(j for j in manifest['jobs'] if chosen['original_candidate'] in j['native_plan']['candidates'])
        inv=WindowsArtifactInventory(root/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],root)
        policy=chosen['selected_policy'];new=dict(original['candidate'],id=chosen['new_model_id']);rows=[]
        for batch in job['native_plan']['batches']:
            if batch['setting']!=original['candidate'] or batch['phase']!='qualified_head_intrinsic_time_scale_TRAIN_R3_images':continue
            raw_path=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
            with np.load(inv.get(raw_path),allow_pickle=False) as a:
                counts=a['pool_counts'];clock=a['time_ms']
                if counts.shape!=(20,3,30000):raise ValueError('Full native output trajectory required')
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
            old=apply_policy(rates,clock,job['decision_readout'],window_ms=1000.)
            value=apply_policy(rates,clock,policy,window_ms=1000.)
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                original_row=old_rows[item['index'],item['repeat']]
                def decoded(v):
                    return dict(choice=int(v['choice'][slot]),tie=bool(v['tie'][slot]),timeout=bool(v['timeout'][slot]),
                        L_s=float(v['neural_latency_ms'][slot]/1000) if np.isfinite(v['neural_latency_ms'][slot]) else None,
                        gap_hz=float(v['confidence_rate_gap_hz'][slot]) if np.isfinite(v['confidence_rate_gap_hz'][slot]) else None)
                if any(original_row[k]!=v for k,v in decoded(old).items()):raise ValueError('Bit-exact original-policy replay failed')
                row=dict(original_row,candidate=new['id'],setting=new,threshold_hz=policy['threshold_hz'],
                    underlying_native_candidate_id=original['candidate']['id'],offline_control_calibrated_readout=True,
                    readout_gate_fraction=policy['gate_fraction'],**row_metadata(policy))
                row.update(decoded(value));require_row_policy(row,policy);rows.append(row)
        if len(rows)!=405 or {(r['index'],r['repeat']) for r in rows}!=set(old_rows):
            raise ValueError('Exactly the same actual405R3 paths required')
        path=output/(new['id']+'_endpoints.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for row in sorted(rows,key=lambda r:(r['index'],r['repeat'])):stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        control=next(v for v in chosen['table'] if v['threshold_hz']==chosen['selected_threshold_hz'])
        entries.append(dict(candidate=new,decision_readout=policy,underlying_candidate=original['candidate'],
            original_fixed20_endpoint=bind(old_path),endpoint_path=str(path),endpoint_sha256=sha(path),
            image_indices=original['image_indices'],native_paths_reused=405,new_native_paths=0,
            readout_eligible=control['eligible'],background_crossings=control['background_crossings'],preferred_control=control['preferred_control'],
            original_policy_bit_exact_replay=True,neural_simulation_not_stopped_by_original_choice=True,
            native_repeats_per_image=3,final_R10_confirmation=False))
    if len(entries)!=proof['new_model_combinations']:raise ValueError('Every and only control-qualified combination must be decoded')
    result=dict(schema='control_calibrated_time_scale_readout_replay_v29',status='independent_replay_and_choice_review_pending',
        registration=bind(registration),native_bank=physical_reg['native_bank'],control_selection=reg['control_selection'],
        control_TRAIN_review=reg['control_TRAIN_review'],candidates=entries,
        original_fixed20_failures_retained=True,new_native_paths=0,native_paths_reused=405*len(entries),
        human_outcomes_read=False,new_observer_fits=0,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=replay(a.registration,a.output)
    print(json.dumps(dict(status=v['status'],models=len(v['candidates']),native_paths_reused=v['native_paths_reused'])))
