"""Independent scalar replay and separate owner reconstruction of new controls."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha,fingerprint
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.check_simple_race_control import scalar_path
from tools.simple_race_observer_inputs import bind,bound,validate_rows
from tools.kaggle_parallel_vision import write_json

def check(bank_path,output):
    bank_path,output=Path(bank_path).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every independent counter review')
    bank=read(bank_path);reg=bound(bank['registration']);proposal=bound(reg['proposal_bank']);original=bound(reg['original_counter_bank']);goal=bound(reg['goal'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered producer/scalar checker changed')
    if bank['schema']!='raw_owned_counter_GP_measurements_v29' or len(bank['tasks'])!=2 or bank['new_Wang_paths']!=0:raise ValueError('Exact non-Wang owned measurement bank required')
    checked=[];physical=logical=0;allowners=set()
    for record in bank['tasks']:
        meta=bound(record);task=meta['task'];old=bound(next(s for s in original['tasks'] if Path(s['path']).parent.name==task));g=goal['tasks'][task]
        for field in ('classes','checkpoint_sha256','mapping_sha256','capsule','positive_scale95','image_indices','samples','stream_template','slots','bin_edges_ticks','full_native_Wang'):
            if meta[field]!=old[field]:raise ValueError('Counter frozen input/sample/clock/slot identity changed')
        cap=FrozenCaseEvidenceCapsule(Path(g['capsule_manifest']['path']).parent,g['capsule_manifest']['sha256'],task,g['identity']['checkpoint_sha256']);raw=cap.arrays['causal-kernel']['test_noisy'];samples=cap.samples['test_noisy'];u=np.load(meta['stream_template']['path'],allow_pickle=False);ids=meta['image_indices']
        if bind(meta['stream_template']['path'])!=meta['stream_template'] or u.shape!=(3,20,30,int(task[0]),128):raise ValueError('Counter streams changed')
        settingkeys=set()
        for group in meta['groups']:
            setting=group['setting'];key=(setting['gain'],setting['contrast'],setting['bound'])
            if key in settingkeys or group['id']!='counter'+task[0]+'-'+fingerprint(dict(task=task,setting=setting))[:12]:raise ValueError('Duplicate/misnamed physical counter model')
            settingkeys.add(key)
            for owner in group['owners']:
                context=owner['context'];name=task,context
                if name in allowners:raise ValueError('Duplicated logical owner')
                allowners.add(name);p=next(p for p in proposal['proposals'] if (p['task'],p['context'])==name)['new_proposals'][0]
                expected={n:p[n] for n in ('logical_candidate_id','original_ownTRAIN_signature','pilot_TRAIN_signature')}
                if p['setting']!=setting or {n:v for n,v in owner.items() if n!='context'}!=expected or p['proposal_origin']!=context:raise ValueError('Another context proposal entered this group')
            if not group['owners']:raise ValueError('Ownerless physical model')
            if bind(group['endpoint']['path'])!=group['endpoint']:raise ValueError('Counter endpoint changed')
            rows=[json.loads(line) for line in Path(group['endpoint']['path']).read_text().splitlines() if line.strip()]
            validate_rows(rows,ids,samples,int(task[0]),dict(id=group['id'],setting=setting),meta);at={(r['index'],r['repeat']):r for r in rows}
            for j,index in enumerate(ids):
                for repeat in (0,1,2):
                    saved=at[index,repeat];actual=scalar_path(raw[index],u[repeat,meta['slots'][j][repeat]],meta['positive_scale95'],setting,np.asarray(meta['bin_edges_ticks']))
                    for field,value in actual.items():
                        if value is None:
                            if saved[field] is not None:raise ValueError('Invented result for missing counter decision')
                        elif field in ('choice','tie','timeout'):
                            if saved[field]!=value:raise ValueError('Scalar counter decision differs')
                        else:np.testing.assert_allclose(saved[field],value,rtol=0,atol=1e-12)
            physical+=len(rows);logical+=len(rows)*len(group['owners']);checked.append(dict(task=task,group=group['id'],endpoint=group['endpoint'],owners=group['owners'],paths=len(rows),status='verified_scalar_replay'))
    if (allowners!={(t,f'{g}_{i}') for t in ('3class','4class') for g in ('source','subject') for i in range(5)}
            or physical!=reg['physical_counter_paths'] or logical!=reg['logical_context_path_views']):raise ValueError('Physical/owned logical coverage incomplete')
    result=dict(schema='independent_owned_counter_GP_bank_v29',status='verified',bank=bind(bank_path),registration=bank['registration'],checked=checked,
        physical_counter_paths_replayed=physical,logical_context_path_views=logical,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=bank['registration'],new_human_fits=0,new_Wang_paths=0,raw_human_outcomes_read=False,held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):r=check(a.bank,a.output)
    print(json.dumps(dict(status=r['status'],paths=r['physical_counter_paths_replayed'])))
