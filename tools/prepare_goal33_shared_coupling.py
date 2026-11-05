"""Learn a bounded proposal direction; actual native coupling fitting is later.

Full original ownTRAIN only. Local reports retain aggregate targets for audit;
the portable NPZ contains learned weights alone, never observations/targets.
The original SNN, parent heads, clean-TRAIN scales and Wang parameters are kept.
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
from behavioral.pilot.observation import make_native
from behavioral.research.goal33_shared_coupling import fit_direction,transform
from behavioral.research.joint_intrinsic_image_plan import load_capsule
from tools.kaggle_parallel_vision import write_json


def prepare_directions(registration,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve proposal preparations')
    output.mkdir(parents=True);cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if bind(ROOT/name)['sha256']!=digest:raise ValueError('Registered coupling preparation source changed')
    if reg['held_outcomes_used'] or reg['rho']!=.01 or reg['diagonal_floor']!=.5:raise ValueError('Fixed ownTRAIN proposal policy required')
    initial=bound(reg['initial_jobs']);initial_root=Path(reg['initial_work'])
    tasks={}
    for task,spec in reg['parents'].items():
        start=time.process_time();score=bound(spec);k=int(task[0])
        if score['status']!='valid' or score['context']!='source_0':raise ValueError('Only independently qualified fixed parent point')
        d=prepare(reg['objective']['path'],score['native_bank']['path'],score['reference_bank']['path'],task,score['parameter_key'])
        native=make_native(d['rows'],k);M=native.matrix[:,:k];H=d['target'].matrix[:,:k]
        fitted=fit_direction(M,H,rho=reg['rho'],diagonal_floor=reg['diagonal_floor'])
        folder=output/task;folder.mkdir()
        portable=folder/'operator_weights.npz'
        np.savez(portable,C_direction=fitted['matrix'],maximum_direction_strength=np.array(fitted['maximum_direction_strength'],dtype=np.float64))
        parent=next(j for j in initial['jobs'] if j['tasks']==[task]);caps=parent['evidence_capsule'];source=initial_root/'source_portable'/task
        cap=load_capsule(source/caps['relative_directory'],caps['manifest_sha256'],task,parent['expected_checkpoint_sha256'][task])
        case='source_0' if k==3 else 'causal-kernel';raw=cap.arrays[case]['test_noisy'];contrast=.25 if k==3 else 1.
        baseline=raw.copy() if contrast==1 else contrast*raw+(1-contrast)*raw.mean(axis=2,keepdims=True)
        identity=transform(baseline,fitted['matrix'],fitted['maximum_direction_strength'],mix=0,gain=1,temporal_tilt=0)
        if identity.tobytes()!=baseline.tobytes() or cap.cases[case]['mapping_sha256']!=score['actual_output_head_sha256']:
            raise ValueError('Parent raw evidence or identity input changed')
        zero=transform(np.zeros_like(baseline),fitted['matrix'],fitted['maximum_direction_strength'],mix=1,gain=1.25,temporal_tilt=.5)
        if np.any(zero!=0):raise ValueError('Empty sensory evidence acquired fabricated activity')
        # Any nonnegative row-stochastic class mixing has max output <=sum input.
        # This bounds the whole three-dimensional box without a remote grid.
        gain_hz=cap.gain_hz(case,16. if k==3 else 8.)
        maximum_rate=float(baseline.sum(2).max()*1.25*1.5*gain_hz)
        if maximum_rate*.0001>1:raise ValueError('Prospective native Poisson domain exceeded; no clipping')
        result=dict(schema='ownTRAIN_class_shared_proposal_direction_v33',status=fitted.pop('status'),task=task,context='source_0',
            parent_measurement=spec,parent_native_endpoint=score['candidate_endpoint'],original_TRAIN_signature=d['fold']['train_signature'],
            human_TRAIN_rows=len(d['train']),native_TRAIN_paths=len(d['rows']),base_head_sha256=score['actual_output_head_sha256'],
            base_checkpoint_sha256=parent['expected_checkpoint_sha256'][task],class_order=list(cap.classes),
            original_static_clean_TRAIN_q95=cap.cases[case]['positive_scale95'],frozen_intrinsic_unit_point=score['unit_point'],
            frozen_circuit_parameters=d['entry']['candidate']['circuit'],fixed_parent_contrast=contrast,
            coupling_direction={n:v.tolist() if isinstance(v,np.ndarray) else v for n,v in fitted.items()},
            local_only_original_human_response_matrix=H.tolist(),local_only_original_native_response_matrix=M.tolist(),
            portable_weights=bind(portable),portable_file_contains_only_learned_weights=True,
            all_input_images=len(raw),identity_is_bit_exact=True,zero_input_stays_zero=True,full_box_maximum_rate_Hz_upper_bound=maximum_rate,
            no_per_image_or_noise_normalization=True,no_class_probabilities_as_sensory_input=True,
            new_native_paths=0,new_remote_submissions=0,new_behavioral_Wang_fit=False,held_human_outcomes_read=False,
            actual_process_seconds=time.process_time()-start,human_fit_accepted=False,goal_complete=False)
        write_json(folder/'proposal_direction.json',result);tasks[task]=bind(folder/'proposal_direction.json')
    manifest=dict(schema='fixed_parent_shared_coupling_proposal_preparation_v33',status='directions_prepared_independent_review_pending_not_a_native_fit',
        registration=bind(registration),tasks=tasks,maximum_optimized_coupling_dimensions=3,
        learned_static_matrix_degrees_of_freedom={'3class':6,'4class':12},
        statement='The convex TRAIN regression supplies only a fixed class-shared proposal direction. Three common settings must be fitted with actual full-Wang J in a fresh identity/history. CPU proxy loss is not a human-fit or GPU improvement.',
        raw_human_upload=False,target_counts_upload=False,new_native_paths=0,held_human_outcomes_read=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=prepare_directions(a.registration,a.output);print(json.dumps(dict(status=v['status'],tasks=list(v['tasks']),new_native_paths=0)))
