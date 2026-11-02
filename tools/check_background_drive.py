"""Check actual frozen inputs, native argument arrays and complete slot plan."""
import argparse
import json
import subprocess
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import sha,write
from tools.build_shared_variability_jobs import checked_reference
from tools.background_drive_source import PARENTS,derive
from behavioral.research.background_drive_plan import make_plan,SETTINGS,NATIVE_SEED,DATA_PHASE
from bridge.background_drive_capsule import batch_input
from decision.config import WangConfig


def runtime_arguments(k):
    # Keep the existing SciPy evidence environment and Brian environment
    # isolated; neither needs a new installation or shared credential change.
    child='''import json,pathlib,sys,hashlib
import numpy as np
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p));k=int(sys.argv[2])
from decision.config import WangConfig
from decision.extended import build_extended_network,ExtendedCircuit
from decision.inputs import RateSchedule
from behavioral.research.background_drive_runtime import snapshot
cfg=WangConfig(k,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
zero=RateSchedule(np.zeros((30000,20,k)))
model=build_extended_network(cfg,backend='numpy',stimulus_rates_hz=zero)
checks=[]
for scale in (1.,.975,1.025):
 actual=snapshot(model,model.run_args(zero,ExtendedCircuit(background_scale=scale)),ExtendedCircuit(background_scale=scale))
 checks.append(dict(scale=scale,arrays={n:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.tobytes()).hexdigest()) for n,v in actual.items()}))
print(json.dumps(dict(actual_Brian_argument_vectors=True,checks=checks)))
'''
    python=ROOT.parent/'work/wang_runtime/Scripts/python.exe'
    run=subprocess.run([str(python),'-I','-c',child,str(ROOT),str(k)],cwd=ROOT,capture_output=True,text=True,timeout=60)
    if run.returncode:raise ValueError('Actual Brian argument check failed: '+run.stderr)
    result=json.loads(run.stdout)
    if result.get('actual_Brian_argument_vectors') is not True:raise ValueError('Missing actual parameter proof')
    return result


def check(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every independent input/preflight result')
    code=['tools/check_background_drive.py','tools/background_drive_source.py','tools/build_background_drive_jobs.py',
          'bridge/background_drive_capsule.py','behavioral/research/background_drive_plan.py',
          'behavioral/research/background_drive_runtime.py']
    for kind,(name,_) in PARENTS.items():
        target=name.replace('input_reliability','background_drive')
        if (ROOT/target).read_bytes()!=derive((ROOT/name).read_bytes(),kind):raise ValueError('Unscoped native runtime change')
        code.append(target)
    tasks={}
    for task in ('3class','4class'):
        parent,capsule,candidate,policy,anchor,sizes,lock=checked_reference(task)
        plan=make_plan(capsule,task,candidate)
        cfg=WangConfig(int(task[0]),batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
        seen={s:set() for s in SETTINGS};maximum=0.;independent_error=0.
        for batch in plan['batches']:
            e,gain,valid,parameters,schedule,audit=batch_input(capsule,batch,cfg)
            expected=np.zeros_like(e)
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                if 'control' in item:
                    hz=np.zeros(cfg.n_choices) if item['control']=='background' else np.full(cfg.n_choices,40.)
                    if item['control']=='preferred':
                        hz[:]=40*(1-.256/(cfg.n_choices-1));hz[item['preferred']]=40*(1+.256)
                    expected[slot]=hz/gain
                else:
                    expected[slot]=capsule.evidence(candidate['evidence_case'],item)
                    if batch['phase']==DATA_PHASE:
                        scale=parameters.background_scale
                        if item['index'] in seen[scale] or item['expected_slot']!=slot:raise ValueError('Duplicate/shifted physical stimulus slot')
                        row=capsule.samples['test_noisy'][item['index']]
                        if any(item[n]!=row[n] for n in ('source_id','label','noise_level')):raise ValueError('Image identity mismatch')
                        seen[scale].add(item['index'])
            np.testing.assert_array_equal(e,expected)
            independent_error=max(independent_error,float(np.max(np.abs(e-expected))))
            maximum=max(maximum,float(np.max(schedule)))
            if np.any(schedule[:500]) or np.any(schedule[10500:]):raise ValueError('Native schedule window changed')
        if any(v!=set(range(180*cfg.n_choices)) for v in seen.values()):raise ValueError('Incomplete source/noise coverage')
        # Exercise the real Brian VariableView dictionaries without compiling or
        # simulating a replacement model. The separate registered CPU probe has
        # already measured actual external spike-source statistics.
        argument_proof=runtime_arguments(cfg.n_choices)
        tasks[task]=dict(batches=len(plan['batches']),noisy_images_per_setting=180*cfg.n_choices,
            new_native_paths_planned=360*cfg.n_choices,scales=list(SETTINGS),maximum_sensory_rate_hz=maximum,
            maximum_unchanged_input_error=independent_error,real_Brian_argument_vectors_checked=True,
            real_Brian_argument_proof=argument_proof,
            plan_sha256=plan['plan_sha256'],fixed_checkpoint_sha256=parent['expected_checkpoint_sha256'][task],
            frozen_mapping_sha256=candidate['mapping_sha256'],protected_equations_and_fixtures_unchanged=True)
    result=dict(status='verified_CPU_inputs_and_parameter_arrays_only',GPU_qualified=False,new_neural_simulations=0,
        tasks=tasks,source_sha256={n:sha(ROOT/n) for n in code},all_actual_image_noise_slots_checked=True,
        native_parameter_effect_requires_GPU=True,raw_human_data_used=False,new_human_fits=0,goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=check(a.output);print(json.dumps(dict(status=r['status'],tasks=r['tasks'])))
