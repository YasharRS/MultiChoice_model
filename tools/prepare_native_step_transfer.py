"""Prepare six dependency-ready native plans, without upload/submission."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_step_plan import make_plan,DATA_PHASE
from bridge.native_step_capsule import NativeStepEvidenceCapsule,batch_input
from decision.config import WangConfig
from tools.prepare_native_residual_rank1 import bind,bound
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def prepare(capsules,output,registration):
    cpu,tick=time.process_time(),time.monotonic();capsules,output,registration=map(lambda p:Path(p).resolve(),(capsules,output,registration))
    if output.exists() or registration.exists():raise FileExistsError('Preserve prospective native transfer preparation')
    inputs=read(capsules);review=bound(inputs['TRAIN_review']);goalpath=ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json';goal=read(goalpath)
    if inputs['status']!='prepared_not_uploaded' or review['status']!='verified':raise ValueError('Reviewed CPU directions and typed capsules required')
    output.mkdir();plans=[];tasks={};path_count=0
    for task,spec in inputs['tasks'].items():
        taskdir=Path(spec['manifest']['path']).parent
        cap=NativeStepEvidenceCapsule(taskdir,spec['manifest']['sha256'],task,goal['tasks'][task]['identity']['checkpoint_sha256'])
        endpoint=spec['reference_endpoint']
        if bind(endpoint['path'])!=endpoint:raise ValueError('Exact old reference endpoints changed')
        refs={(r['index'],r['repeat']):r for r in read_native(endpoint['path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)}
        contexts=spec['contexts'];cfg=WangConfig(int(task[0]),batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        for account in [a for a in goal['allocation'] if a['task']==task]:
            shard=account['shard_index'];names=[n for i,n in enumerate(contexts) if i%3==shard]
            p=make_plan(cap,task,spec['reference'],spec['pilot_image_indices'],names)
            maximum=0.;seen=set()
            for b in p['batches']:
                e,g,valid,parameters,schedule,audit=batch_input(cap,b,cfg)
                maximum=max(maximum,float(np.max(e)*g))
                if schedule.shape!=(30000,20,int(task[0])) or np.any(schedule[:500]) or np.any(schedule[10500:]):
                    raise ValueError('Actual sensory clock changed')
                for slot,item in enumerate(b['items']):
                    if item is None:
                        if np.any(e[slot]) or np.any(schedule[:,slot]):raise ValueError('Padding produces sensory input')
                        continue
                    if b['phase']!=DATA_PHASE:continue
                    r=refs[item['index'],item['repeat']];name=b['setting']['evidence_case']
                    if (slot!=r['slot'] or slot!=item['expected_slot'] or r['native_seed']!=2026110201
                            or any(item[n]!=r[n] for n in ('source_id','label','noise_level'))
                            or item['source_id'] not in cap.human_contexts[name]['allowed_TRAIN_source_ids']):
                        raise ValueError('OwnTRAIN/source/noise/physical reference slot mismatch')
                    key=name,item['index'],item['repeat']
                    if key in seen:raise ValueError('Physical native path duplicated')
                    seen.add(key)
            if len(seen)!=p['coverage']['native_data_paths']:raise ValueError('Planned native paths incomplete')
            path=output/(task+'_shard'+str(shard)+'.json');write_json(path,p);path_count+=len(seen)
            plans.append(dict(account,plan=bind(path),canonical_batches=len(p['batches']),native_data_paths=len(seen),
                contexts=names,actual_input_program_preflight=True,maximum_Hz=maximum))
        tasks[task]=dict(manifest=spec['manifest'],identity=goal['tasks'][task]['identity'],reference=spec['reference'],
            reference_endpoint=endpoint,qualified_source_contexts=5,registered_step_heads=len(contexts),reference_q95=spec['unchanged_reference_q95'])
    if path_count!=10080 or set(tasks)!={'3class','4class'}:raise ValueError('Exact new amplitude scope differs')
    design=dict(schema='prospective_native_rank1_actual_residual_transfer_v29',status='plans_preflighted_packaging_pending',
        recorded_at=datetime.now(timezone.utc).isoformat(),goal=bind(goalpath),capsule_preparation=bind(capsules),TRAIN_review=inputs['TRAIN_review'],
        tasks=tasks,allocation=goal['allocation'],plans=plans,native_data_paths=path_count,native_repeats=3,
        source_images_per_class_in_original_pilot=12,all5noise_versions=True,
        source_scope='Only the ownTRAIN intersection of the predeclared common nativeBOpilot for each independently qualified head; no outer-held paths/score in this transfer.',
        reference='Matching cached actual reference repeats0/1/2, physicalseed2026110201 and exactslots; neither replays nor controls add observations.',
        changed=['Registered gamma.25/.5 on the exact existing humanTRAIN rank1 direction; native benefit unproven'],
        fixed=['SNN/R-STDP weights','thresholds/preprocessing','firstspikes3x3/30bins/RFFbasis','referenceq95','gain16/8','full2000neuron Wang','dt.1ms/Euler/float64','NMDA/delay/refractory','originaltaskreadout20Hz50ms/50msdwell/K3gate.25/K4gate0'],
        comparison='After independent native-bank verification, fit at most20new same-family ownTRAIN reporters, reusing matching exactreference maps. Report originalJ and adapter-penalizedJ separately; require unchanged choice/bias/tie/timeout guards before any held followup.',
        step_proposal=inputs['step_proposal'],registered_gamma_values=[.25,.5],cached_gamma_values=[0.,1.],
        complexity_penalty=dict(eta=1.,formula='||W-W0||F²/||W0||F²',new_history_only=True),
        packaging_requires=['protected native stepping AST','private owned exact source/heads and truthful supervision role','freshquota','source/output+512MiB storageforecast','isolated imports','all packagedprograms/oldanchor preflight','independent R3collector and unique finitepreservingcontroller'],
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_native_step_transfer.py','behavioral/research/native_step_plan.py','bridge/native_step_capsule.py')},
        raw_human_uploaded=False,new_remote_jobs=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,final_identity_R10=False,goal_complete=False)
    write_json(registration,design);write_json(output/'preparation.json',dict(status=design['status'],design=bind(registration),plans=plans,
        new_remote_jobs=0,actual_input_programs_executed=sum(v['canonical_batches'] for v in plans),actual_process_seconds=design['actual_process_seconds']))
    return design


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capsules',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--registration',type=Path,required=True);a=p.parse_args()
    r=prepare(a.capsules,a.output,a.registration);print(json.dumps(dict(status=r['status'],planned_paths=r['native_data_paths'],batches=[p['canonical_batches'] for p in r['plans']],new_jobs=r['new_remote_jobs'],actual_process_seconds=r['actual_process_seconds'])))
