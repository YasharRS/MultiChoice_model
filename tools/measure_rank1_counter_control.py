"""Same new heads/input, unchanged simpler counter; no behavioral fitting."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.bernoulli_race import simulate,RaceSetting
from bridge.native_residual_capsule import NativeResidualEvidenceCapsule
from tools.native_residual_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
REG=ROOT/'research/RANK1_SIMPLER_COUNTER_CONTROL_20261103_v29.json'


def register():
    if REG.exists():raise FileExistsError('Preserve the prospective control design')
    original=ROOT/'research/SIMPLE_TEMPORAL_RACE_REVIEW_20261103_v29.json';seal=read(original)
    transport=BASE/'native_residual_rank1_transport_01/preparation.json'
    names=('tools/measure_rank1_counter_control.py','tools/check_rank1_counter_control.py',
        'behavioral/research/bernoulli_race.py','tools/check_simple_race_control.py',
        'tools/simple_race_observer_inputs.py','bridge/native_residual_capsule.py')
    reg=dict(schema='prospective_same_rank1_head_simpler_counter_control_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),added_value_design=bind(ROOT/'research/WANG_ADDED_VALUE_DESIGN_20261103_v29.json'),
        typed_capsule_preparation=bind(transport),original_counter_stage=bind(original),
        original_counter_bank=seal['raw_bank'],original_counter_review=seal['independent_scalar_replay'],
        native_design=bind(ROOT/'research/NATIVE_RESIDUAL_RANK1_TRANSFER_20261103_v29.json'),
        source_sha256={n:sha(ROOT/n) for n in names},counter_parameters='Exactly the previous eight outcome-independent Sobol initial settings/task. No old human loss or outcome-adaptive parameter point transferred to the new head identity.',
        contexts='The same five qualified ownTRAIN source-heads/task and only the identical native transfer images; all5noises/source and3reference repeat/slot assignments.',
        expected_counter_paths=60480,settings_per_head=12,head_count=10,
        exact_native_input_control='In addition to the old8Sobolsettings, four common integer bounds8/32/64/128 hold gain16/8 andcontrast1 exactly at the actual native transfer input. Keep this matched-rate family separate from the freely tuned3Dcounter family.',
        fairness='Same raw head evidence/static referenceq95/inputclock and original counter PCG64template. Same 3D counter law, no leak/background/forced answer/extra noise. Later matched ownTRAIN reporter and own-head tuning remain necessary; initial data alone are not a tuned added-value comparison.',
        interpretation='Custom independent counter control; neither full nor light Wang, neither exact LBA/LCA, nor a causal recurrence ablation. Counter gap is an event-counter rate, not biological firing. CPU uniforms are not claimed bit-identical to CUDA random inputs.',
        new_counter_measurement_only=True,raw_human_outcomes_read=False,held_outcomes_used=False,
        maximum_local_processes=1,forecast_local_bytes=80*1024**2,save_reserve_bytes=512*1024**2,
        new_Wang_paths=0,new_human_fits=0,remote_submissions=0,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(REG,reg);return reg


def run(output):
    cpu,tick=time.process_time(),time.monotonic();output=Path(output).resolve();reg=read(REG)
    if output.exists():raise FileExistsError('Preserve every measured counter bank')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered counter source changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:raise OSError('Native backups and save reserve take priority')
    previous=bound(reg['original_counter_bank']);oldreview=bound(reg['original_counter_review']);transport=bound(reg['typed_capsule_preparation']);design=bound(reg['native_design'])
    if oldreview['status']!='verified' or oldreview['bank']!=reg['original_counter_bank']:raise ValueError('Original independent counter proof required')
    output.mkdir();tasks=[];total=0
    for task,spec in transport['tasks'].items():
        goal=bound(reg['goal'])['tasks'][task]
        cap=NativeResidualEvidenceCapsule(Path(spec['manifest']['path']).parent,spec['manifest']['sha256'],task,goal['identity']['checkpoint_sha256'])
        old=bound(next(v for v in previous['tasks'] if Path(v['path']).parent.name==task))
        if bind(old['stream_template']['path'])!=old['stream_template']:raise ValueError('Original PCG64 stream bytes changed')
        template=np.load(old['stream_template']['path'],allow_pickle=False);positions={index:j for j,index in enumerate(old['image_indices'])}
        folder=output/task;folder.mkdir();heads=[]
        for name,c in cap.human_contexts.items():
            owned=[p for p in design['plans'] if p['task']==task and name in p['contexts']]
            if len(owned)!=1:raise ValueError('Exactly one native owner/head required')
            plan=bound(owned[0]['plan']);ids=plan['coverage']['image_indices_by_context'][name]
            if any(cap.samples['test_noisy'][i]['source_id'] not in c['allowed_TRAIN_source_ids'] for i in ids):raise ValueError('Outer-held source entered counter control')
            slots=np.asarray([old['slots'][positions[i]] for i in ids],dtype=int)
            meta=dict(context=name,head_training_context=c['context'],mapping_sha256=c['mapping_sha256'],
                original_ownTRAIN_signature=c['ownTRAIN_signature_sha256'],pilot_TRAIN_signature=c['pilot_TRAIN_signature_sha256'],
                image_indices=ids,slots=slots.tolist(),stream_template=old['stream_template'],bin_edges_ticks=old['bin_edges_ticks'],
                positive_scale95=spec['unchanged_reference_q95'],candidates=[],human_supervised_connector=True,full_native_Wang=False)
            e=cap.arrays[name]['test_noisy'][ids]
            points=[dict(p,point_type='free_input_initial',parent_initial_point=p['id']) for p in old['candidates']]
            gain=design['tasks'][task]['reference']['gain']
            points.extend(dict(id='fixed-input-bound-'+str(bound),unit_point=None,
                setting=dict(gain=gain,contrast=1.,bound=bound),point_type='fixed_actual_native_input',parent_initial_point=None)
                for bound in (8,32,64,128))
            for prior in points:
                setting=RaceSetting(**prior['setting']);identity='rank1-counter-'+task[0]+'c-'+c['context']+'-'+prior['id']
                result=simulate(e,slots,meta['positive_scale95'],setting,template)
                path=folder/(identity+'.jsonl')
                with path.open('x',encoding='utf8') as stream:
                    for at,i in enumerate(ids):
                        for repeat in (0,1,2):
                            sample=cap.samples['test_noisy'][i]
                            row=dict(index=i,source_id=sample['source_id'],label=sample['label'],noise_level=sample['noise_level'],
                                repeat=repeat,slot=int(slots[at,repeat]),choice=int(result['choice'][at,repeat]),
                                tie=bool(result['tie'][at,repeat]),timeout=bool(result['timeout'][at,repeat]),
                                model='independent_Bernoulli_race_control',full_native_Wang=False,candidate=identity,setting=prior['setting'],
                                CPU_stream_template_sha256=meta['stream_template']['sha256'],mapping_sha256=c['mapping_sha256'],head_training_context=c['context'])
                            for field in ('L_s','gap_hz','signed_gap_hz'):
                                row[field]=float(result[field][at,repeat]) if np.isfinite(result[field][at,repeat]) else None
                            row['causal_counter_rates_hz']=result['causal_counter_rates_hz'][at,repeat].tolist() if row['choice']>=0 else None
                            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                meta['candidates'].append(dict(id=identity,setting=prior['setting'],
                    unit_point=prior['unit_point'],point_type=prior['point_type'],parent_initial_point=prior['parent_initial_point'],
                    endpoint=bind(path),actual_counter_paths=3*len(ids),status='generated_requires_scalar_replay'))
                total+=3*len(ids);write_json(folder/(c['context']+'_manifest.json'),meta)
            heads.append(bind(folder/(c['context']+'_manifest.json')))
            print(json.dumps(dict(task=task,context=name,settings=12,counter_paths=3*len(ids)*12,new_Wang_paths=0)),flush=True)
        taskpath=folder/'manifest.json';write_json(taskpath,dict(task=task,typed_capsule=spec['manifest'],heads=heads,full_native_Wang=False));tasks.append(bind(taskpath))
    if total!=reg['expected_counter_paths']:raise ValueError('Registered counter coverage differs')
    value=dict(schema='raw_rank1_head_simpler_counter_bank_v29',status='requires_independent_scalar_replay',registration=bind(REG),tasks=tasks,
        actual_counter_paths=total,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=bind(BASE/'native_residual_rank1_stage_closure_01.json'),new_Wang_paths=0,new_human_fits=0,
        raw_human_outcomes_read=False,held_outcomes_used=False,remote_submissions=0,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output/'manifest.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:value=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):value=run(a.output)
    print(json.dumps({n:value[n] for n in ('schema','status','actual_counter_paths','actual_process_seconds') if n in value}))
