"""Measure owned GP proposals with the unchanged non-Wang counter dynamics."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,json,re,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha,fingerprint
from behavioral.research.bernoulli_race import simulate,RaceSetting
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.simple_race_observer_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/SIMPLE_RACE_ADAPTIVE_MEASUREMENT_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
CONTEXTS={f'{g}_{i}' for g in ('source','subject') for i in range(5)}

def groups(proposals,task):
    if task not in ('3class','4class'):raise ValueError('Registered task required')
    selected=[p for p in proposals['proposals'] if p['task']==task]
    if len(selected)!=10 or {p['context'] for p in selected}!=CONTEXTS:raise ValueError('All original10owncontexts required')
    merged={}
    for p in selected:
        if len(p['new_proposals'])!=1:raise ValueError('Exactly one registered owned suggestion/context required')
        point=p['new_proposals'][0];setting=point['setting'];RaceSetting(**setting)
        gain0={'3class':16.,'4class':8.}[task]
        if not gain0/4<=setting['gain']<=gain0*2:raise ValueError('Outside original registered gain range')
        if any(not re.fullmatch('[0-9a-f]{64}',point[n]) for n in ('original_ownTRAIN_signature','pilot_TRAIN_signature')):raise ValueError('Original and pilot ownTRAIN signatures required')
        if point['proposal_origin']!=p['context'] or point['logical_candidate_id']!='race-v29-'+task+'-'+p['context']+'-f1':raise ValueError('Foreign control suggestion owner')
        name='counter'+task[0]+'-'+fingerprint(dict(task=task,setting=setting))[:12]
        if name not in merged:merged[name]=dict(id=name,setting=setting,owners=[])
        if merged[name]['setting']!=setting:raise ValueError('Physical parameter fingerprint collision')
        merged[name]['owners'].append(dict(context=p['context'],logical_candidate_id=point['logical_candidate_id'],original_ownTRAIN_signature=point['original_ownTRAIN_signature'],pilot_TRAIN_signature=point['pilot_TRAIN_signature']))
    return [dict(merged[n],owners=sorted(merged[n]['owners'],key=lambda p:p['context'])) for n in sorted(merged)]

def register():
    if REG.exists():raise FileExistsError('Preserve prospective control measurement registration')
    proposals=BASE/'simple_counter_context_GP_01/proposals.json';p=read(proposals);gp=bound(p['registration']);obs=bound(gp['counter_observer_registration'])
    if p['status']!='proposals_require_actual_counter_measurement' or p['held_evaluation_performed']:raise ValueError('Actual ownTRAIN suggestions required')
    physical={t:groups(p,t) for t in ('3class','4class')}
    names=('tools/measure_simple_race_proposals.py','tools/check_simple_race_proposals.py','behavioral/research/bernoulli_race.py','tools/check_simple_race_control.py')
    r=dict(schema='prospective_owned_counter_GP_measurement_v29',registered_at=datetime.now(timezone.utc).isoformat(),proposal_bank=bind(proposals),
        counter_observer_registration=gp['counter_observer_registration'],original_counter_bank=obs['counter_bank'],original_counter_bank_review=obs['counter_bank_review'],goal=obs['goal'],
        source_sha256={n:sha(ROOT/n) for n in names},physical_groups=physical,logical_owners=20,
        physical_counter_paths=sum(len(physical[t])*60*int(t[0])*3 for t in physical),logical_context_path_views=12600,
        inputs='Same frozen visual-only raw evidence/staticq95/30bins/50-1050ms/oldpairedR3slots/PCG64template; no changedSNN, readout law or extra noise.',
        ownership='Only independently identical complete setting shares a physical path file; each logical owner keeps its original ownTRAIN signatures. Shared paths are not additional repetitions.',
        forecast_local_bytes=100*1024**2,save_reserve_bytes=512*1024**2,full_native_Wang=False,new_Wang_paths=0,
        raw_human_rows_used=False,held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(REG,r);return r

def run(output):
    output=Path(output).resolve();reg=read(REG);tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Never replace/repeat a recorded counter measurement')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective counter producer/checker changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:raise OSError('Preserved native outputs/save reserve must remain affordable')
    proposals=bound(reg['proposal_bank']);original=bound(reg['original_counter_bank']);goal=bound(reg['goal']);output.mkdir(parents=True);tasks=[]
    for task in ('3class','4class'):
        if groups(proposals,task)!=reg['physical_groups'][task]:raise ValueError('Owned physical grouping changed')
        spec=goal['tasks'][task];old=bound(next(s for s in original['tasks'] if Path(s['path']).parent.name==task));cap=FrozenCaseEvidenceCapsule(Path(spec['capsule_manifest']['path']).parent,spec['capsule_manifest']['sha256'],task,spec['identity']['checkpoint_sha256'])
        ids=old['image_indices'];samples=cap.samples['test_noisy'];e=cap.arrays['causal-kernel']['test_noisy'][ids];template=np.load(old['stream_template']['path'],allow_pickle=False)
        if bind(old['stream_template']['path'])!=old['stream_template']:raise ValueError('Old common counter streams changed')
        folder=output/task;folder.mkdir();meta={n:old[n] for n in ('task','classes','checkpoint_sha256','mapping_sha256','capsule','positive_scale95','image_indices','samples','stream_template','slots','bin_edges_ticks','full_native_Wang')};meta.update(status='generating_owned_counter_measurements',groups=[])
        for group in reg['physical_groups'][task]:
            start=time.process_time();result=simulate(e,np.asarray(meta['slots'],int),meta['positive_scale95'],RaceSetting(**group['setting']),template);path=folder/(group['id']+'.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for at,index in enumerate(ids):
                    for repeat in (0,1,2):
                        sample=samples[index];row=dict(index=index,source_id=sample['source_id'],label=sample['label'],noise_level=sample['noise_level'],repeat=repeat,slot=meta['slots'][at][repeat],choice=int(result['choice'][at,repeat]),tie=bool(result['tie'][at,repeat]),timeout=bool(result['timeout'][at,repeat]),
                            model='independent_Bernoulli_race_control',full_native_Wang=False,candidate=group['id'],setting=group['setting'],CPU_stream_template_sha256=meta['stream_template']['sha256'])
                        for field in ('L_s','gap_hz','signed_gap_hz'):row[field]=float(result[field][at,repeat]) if np.isfinite(result[field][at,repeat]) else None
                        row['causal_counter_rates_hz']=result['causal_counter_rates_hz'][at,repeat].tolist() if row['choice']>=0 else None
                        stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            meta['groups'].append(dict(group,status='generated_requires_scalar_replay',endpoint=bind(path),actual_counter_paths=len(ids)*3,actual_process_seconds=time.process_time()-start));write_json(folder/'manifest.json',meta)
            print(json.dumps(dict(task=task,group=group['id'],physical_paths=len(ids)*3,logical_owners=len(group['owners']))),flush=True)
        meta['status']='owned_counter_measurements_require_independent_verification';write_json(folder/'manifest.json',meta);tasks.append(bind(folder/'manifest.json'))
    result=dict(schema='raw_owned_counter_GP_measurements_v29',status='requires_independent_scalar_replay',registration=bind(REG),tasks=tasks,
        physical_counter_paths=reg['physical_counter_paths'],logical_context_path_views=reg['logical_context_path_views'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=reg['proposal_bank'],new_human_fits=0,new_Wang_paths=0,remote_submissions=0,held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:r=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(BASE.parent/'cpu_fit_slots',timeout=60):r=run(a.output)
    print(json.dumps(dict(status=r.get('status'))))
