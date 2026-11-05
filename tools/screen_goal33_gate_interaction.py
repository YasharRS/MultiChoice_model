"""One registered gate-by-intrinsic interaction on preserved K3 spike counts.

This is a derived readout view, never a new simulation/repetition or an Ax
observation in the old six-intrinsic/fixed-gate history. Only source0 TRAIN
choices are screened; poor choices cannot be rescued by fitting a reporter.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import prepare,read,bind,bound
from tools.windows_artifact_inventory import WindowsArtifactInventory
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from behavioral.research.control_eligibility import preferred_response
from behavioral.pilot.observation import make_native
from behavioral.research.population_gain_fit import metrics,GUARDS
from decision.readout import causal_rates
from tools.kaggle_parallel_vision import write_json


def screen(registration,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve every screen')
    output.mkdir(parents=True);cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    if reg['source']!=bind(__file__) or reg['held_outcomes_used'] or reg['gate_levels']!=[.25,0.]:
        raise ValueError('Exactly one fixed-point by two-gate control required')
    score=bound(reg['measurement']);d=prepare(reg['objective']['path'],score['native_bank']['path'],score['reference_bank']['path'],'3class',score['parameter_key'])
    results=[];proofs=[]
    for arm,bank,key in (('candidate',d['bank'],'rows'),('reference',d['reference_bank'],'reference')):
        original={ (r['batch'],r['slot']):r for r in d[key] }
        name=next(iter(original.values()))['physical_native_path']['ref']
        manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state'])
        job=next(j for j in manifest['jobs'] if j['kernel_slug']==name)
        root=Path(bank['terminal_state']['path']).parent
        inv=WindowsArtifactInventory(root/'artifact_inventory'/(job['job']+'.json'),job,terminal['jobs'][job['job']],root)
        old=dict(job['decision_readout']);new=dict(old,gate_fraction=0.)
        if old!=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25):
            raise ValueError('Exact original policy required')
        controls={};rows=[];checked=0;actual_sources=set(d['fold']['train_ids'])
        for batch in job['native_plan']['batches']:
            index=batch['index'];prefix=f'human_outputs/batches/batch_{index:04d}/';control=batch['phase'] in ('background_control','rotating_control')
            if not control and not any(b==index for b,_ in original):continue
            meta=inv.json(prefix+'batch.json')
            if meta['items']!=batch['items'] or meta['decision_readout_policy']!=old:raise ValueError('Actual source/slot/readout alignment changed')
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:
                counts,clock=z['pool_counts'],z['time_ms']
                if counts.shape!=(20,3,30000) or counts.dtype.kind not in 'ui' or np.any(counts>240):raise ValueError('Full native geometry required')
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
            replay=apply_policy(rates,clock,old,window_ms=1000.)
            with np.load(inv.get(prefix+'selected_readout.npz'),allow_pickle=False) as z:
                if set(z.files)!=set(replay) or any(not np.allclose(z[n],v,rtol=1e-10,atol=1e-8,equal_nan=True) for n,v in replay.items()):
                    raise ValueError('Original gate.25 failed byte-owned native readout replay')
            decoded=apply_policy(rates,clock,new,window_ms=1000.);checked+=1
            if control:
                if batch['phase']=='background_control':controls['background_crossings']=int((~decoded['timeout']).sum())
                else:controls['preferred']=preferred_response(batch['items'],decoded['choice'],3)
                if len(controls)==2 and (controls['background_crossings']>1 or not controls['preferred']['eligible']):break
                continue
            for (b,slot),saved in original.items():
                if b!=index:continue
                if saved['source_id'] not in actual_sources:raise ValueError('Held source leaked into screen')
                row=dict(saved,choice=int(decoded['choice'][slot]),tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]),
                    L_s=float(decoded['neural_latency_ms'][slot]/1000) if np.isfinite(decoded['neural_latency_ms'][slot]) else None,
                    gap_hz=float(decoded['confidence_rate_gap_hz'][slot]) if np.isfinite(decoded['confidence_rate_gap_hz'][slot]) else None,
                    readout_gate_fraction=0.,derived_readout_view='gate0_on_same_actual_R1_activity',**row_metadata(new))
                rows.append(row)
        eligible=controls.get('background_crossings',21)<=1 and controls.get('preferred',{}).get('eligible',False)
        case=dict(arm=arm,new_policy=new,old_policy=old,controls=controls,native_control_eligible=eligible,
            old_metrics=d['models'][arm],new_metrics=None,qualifies_for_matched_observation_fit=False,
            canonical_activity_batches_replayed=checked,new_neural_paths=0,new_independent_repetitions=0)
        if eligible:
            if len(rows)!=420 or len({r['index'] for r in rows})!=420:raise ValueError('Complete original TRAIN native coverage required')
            native=make_native(rows,3)
            if native.groups!=d['target'].groups:raise ValueError('Class/noise alignment changed')
            m=metrics(d['target'].matrix,native.matrix,3);case['new_metrics']=m
            case['deltas_vs_own_original_gate']={n:m[n]-d['models'][arm][n] for n in GUARDS}
            case['deltas_vs_original_static_reference']={n:m[n]-d['models']['reference'][n] for n in GUARDS}
            case['qualifies_for_matched_observation_fit']=all(v<=1e-12 for ds in (case['deltas_vs_own_original_gate'],case['deltas_vs_original_static_reference']) for v in ds.values())
            target=output/(arm+'_gate0_TRAIN_endpoints.jsonl')
            with target.open('x',encoding='utf-8') as f:
                for row in sorted(rows,key=lambda r:r['index']):f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            case['derived_ENDPOINTS_not_new_repetitions']=bind(target)
        results.append(case);proofs.append(dict(arm=arm,original_bank=score['native_bank'] if arm=='candidate' else score['reference_bank'],inventory=bind(inv.path)))
    value=dict(schema='fixed_K3_gate_intrinsic_choice_interaction_v1',status='completed_ownTRAIN_screen',registration=bind(registration),cases=results,provenance=proofs,
        original_TRAIN_signature=d['fold']['train_signature'],human_TRAIN_rows=len(d['train']),original_neural_repeats_per_image=1,
        current_six_dimensional_Ax_history_modified=False,original_model_or_acceptance_changed=False,
        new_fits=0,new_neural_paths=0,held_human_outcomes_read=False,original_rows_removed=0,
        observation_fit_performed=False,new_model_selected=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();v=screen(a.registration,a.output)
    print(json.dumps(dict(status=v['status'],cases=[{k:c[k] for k in ('arm','native_control_eligible','qualifies_for_matched_observation_fit','new_metrics')} for c in v['cases']])))
