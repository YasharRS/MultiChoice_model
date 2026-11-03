"""Register six paired-R3 native noise plans; no fit, upload or submission."""
from datetime import datetime,timezone
from pathlib import Path
import json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from behavioral.research.background_variance_plan import make_plan,DATA_PHASE
from bridge.background_variance_capsule import batch_input
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.config import WangConfig


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def prepare():
    start,cpu=time.monotonic(),time.process_time()
    goalpath=ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json';goal=read(goalpath)
    proof=ROOT/'research/WANG_BACKGROUND_VARIANCE_CPU_REVIEW_20261103_v29.json';review=read(proof)
    if goal['status']!='active' or review['status']!='CPU_verified_native_preparation_pending':
        raise ValueError('Active Goal and independently reviewed new physics required')
    for name in ('registration','producer_proof','independent_review','costs'):
        if bind(review[name]['path'])!=review[name]:raise ValueError('CPU prerequisite changed')
    local=ROOT.parent/'work/pooled_human_fit_20261103_v29';folder=local/'background_variance_inputs_01'
    reg=ROOT/'research/WANG_BACKGROUND_VARIANCE_NATIVE_DESIGN_20261103_v29.json'
    if folder.exists() or reg.exists():raise FileExistsError('Preserve prospective plans')
    folder.mkdir();tasks={};plans=[];total=0
    for task,spec in goal['tasks'].items():
        capref=spec['capsule_manifest']
        cap=FrozenCaseEvidenceCapsule(Path(capref['path']).parent,capref['sha256'],task,spec['identity']['checkpoint_sha256'])
        cfg=WangConfig(int(task[0]),stim_off_ms=1050,seed=2026110201)
        image_union=set();source_union=set();taskpaths=0
        for a in [a for a in goal['allocation'] if a['task']==task]:
            p=make_plan(cap,task,spec['reference_candidate'],a['shard_index'])
            ids=set(p['coverage']['image_indices'])
            if image_union&ids:raise ValueError('Source/account shards overlap')
            image_union|=ids;maximum=0.;n=0
            for b in p['batches']:
                e,gain,valid,params,schedule,audit=batch_input(cap,b,cfg)
                if schedule.shape!=(30000,20,int(task[0])) or np.any(schedule[:500]) or np.any(schedule[10500:]):
                    raise ValueError('Actual full sensory input clock changed')
                maximum=max(maximum,float(np.max(schedule)))
                for slot,item in enumerate(b['items']):
                    if item is None:
                        if np.any(e[slot]) or np.any(schedule[:,slot]):raise ValueError('Padding generated input')
                    elif b['phase']==DATA_PHASE:
                        if slot!=item['expected_slot'] or item['index'] not in ids:raise ValueError('Image/slot misalignment')
                        n+=1
            if n!=p['coverage']['native_data_paths']:raise ValueError('Physical path scope differs')
            path=folder/(task+'_shard'+str(a['shard_index'])+'.json');write_json(path,p)
            plans.append(dict(a,plan=bind(path),canonical_batches=len(p['batches']),native_data_paths=n,
                candidate_ids=p['coverage']['candidate_ids'],maximum_Hz=maximum,all_actual_input_programs_executed=True))
            taskpaths+=n
        source_union={cap.samples['test_noisy'][i]['source_id'] for i in image_union}
        if len(image_union)!=60*int(task[0]) or len(source_union)!=12*int(task[0]):raise ValueError('Common original balanced pilot coverage differs')
        tasks[task]=dict(capsule_manifest=capref,identity=spec['identity'],reference=spec['reference_candidate'],
            pilot_images=sorted(image_union),source_images=len(source_union),native_paths=taskpaths)
        total+=taskpaths
    if total!=2520 or len(plans)!=6:raise ValueError('Exactly two points/tasks, R3, original balanced pilot required')
    design=dict(schema='prospective_native_background_variance_paired_R3_design_v29',status='prepared_before_native_outcomes',
        registered_at=datetime.now(timezone.utc).isoformat(),goal=bind(goalpath),CPU_physical_review=bind(proof),
        prior_GPU_costs=bind(local/'account_costs_after_native_step_01.json'),prior_local_costs=review['costs'],
        parameter_order=['background_jump_scale'],new_values=[1.5,2.],cached_reference_value=1.,
        proposed_mechanism='Native independent E/I AMPA jumps multiplied by eta and rates divided by eta; mean per-step increment unchanged. Finite Bernoulli variance ratio (eta-p0)/(1-p0).',
        alternative_explanation='Human between-person heterogeneity is not distinguished by current response diversity; more model noise alone cannot count as better fit.',
        allocation=goal['allocation'],plans=plans,tasks=tasks,native_data_paths=2520,actual_repeats_per_image=3,
        source_images_per_class=12,all_five_noise_versions=True,
        source_selection='Original source-only SHA256 Wang-BO-v29 seed0 common pilot; four sources/class/account, no human outcomes read.',
        ownTRAIN_comparison='Original protocol01 five source plus five subject contexts; only ownTRAIN human outcomes may score/select/calibrate. Same source/noise masks, cached eta1 R3 and original seven-parameter observer family/margins. No scores from other contexts enter a history.',
        choice_first='Every candidate needs native controls and unchanged separate JSD/accuracy/bias/tie/timeout guards before any new report fitting. Greater diversity alone is not acceptance.',
        objective=goal['objective'],validation=goal['validation'],protected_incumbents=goal['protected_incumbents'],
        fixed=['SNN/R-STDP','saved thresholds','reference preprocessing','firstspikes3x3/30bins','RMS/RFF','visual TRAIN-only W0','q95','gain16/8','contrast1','all recurrent parameters','input50-1050ms','sim3000ms','2000neurons/20circuits/device','.1msEulerfloat64','NMDA/delay/refractory','20Hz50mscausal/50msdwell/K3gate.25/K4gate0'],
        prerequisites_before_data=['Exact source/privacy/T4 metadata','Both actual distinct GPU CPU-CUDA fixture gates','eta1 bit-exact old actual-image count/raster replay','serial/concurrent native equality and measured overlap','Actual rate/jump array audit','Every eta own background/rotating and response-sensitivity controls'],
        source_hashes={n:sha(ROOT/n) for n in ['tools/prepare_background_variance_native.py','behavioral/research/background_variance_plan.py','bridge/background_variance_capsule.py','behavioral/research/background_variance_runtime.py','behavioral/research/background_variance_gpu.py','tools/background_variance_source.py']},
        fallback='Retain matching reference if a new point is invalid/nonimproving. Negative science is not infrastructure failure; no automatic denser-grid retries.',
        new_remote_jobs=0,human_rows_uploaded=False,human_targets_uploaded=False,human_fit_accepted=False,
        final_R10_confirmation=False,goal_complete=False,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    write_json(reg,design);write_json(folder/'preparation.json',dict(status='prepared_not_uploaded_not_submitted',
        design=bind(reg),tasks=tasks,plans=plans,native_data_paths=total,new_remote_jobs=0,actual_process_seconds=design['process_seconds']))
    return design


if __name__=='__main__':
    r=prepare();print(json.dumps(dict(status=r['status'],native_paths=r['native_data_paths'],batches=[p['canonical_batches'] for p in r['plans']],new_remote_jobs=0)))
