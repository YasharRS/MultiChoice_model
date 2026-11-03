"""Scalar replay of the new-head counter control; no human outcomes or fit."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_residual_capsule import NativeResidualEvidenceCapsule
from tools.native_residual_behavior_inputs import bind,bound
from tools.simple_race_observer_inputs import validate_rows
from tools.check_simple_race_control import scalar_path
from tools.kaggle_parallel_vision import write_json


def check(bankpath,output):
    cpu,tick=time.process_time(),time.monotonic();bankpath,output=Path(bankpath).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent control review')
    bank=read(bankpath);reg=bound(bank['registration']);original=bound(reg['original_counter_bank']);goal=bound(reg['goal']);design=bound(reg['native_design'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective counter/scalar source changed')
    if bank['schema']!='raw_rank1_head_simpler_counter_bank_v29' or bank['new_Wang_paths']!=0 or bank['new_human_fits']!=0:
        raise ValueError('Explicit simpler-control measurement required')
    total=0;checked=[];owners=set()
    for taskref in bank['tasks']:
        taskmeta=bound(taskref);task=taskmeta['task'];k=int(task[0]);old=bound(next(v for v in original['tasks'] if Path(v['path']).parent.name==task))
        capref=taskmeta['typed_capsule'];cap=NativeResidualEvidenceCapsule(Path(capref['path']).parent,capref['sha256'],task,goal['tasks'][task]['identity']['checkpoint_sha256'])
        if capref!=design['tasks'][task]['manifest'] or taskmeta['full_native_Wang'] is not False:
            raise ValueError('Wrong supervised input capsule or model family')
        if bind(old['stream_template']['path'])!=old['stream_template']:raise ValueError('Frozen counter streams changed')
        u=np.load(old['stream_template']['path'],allow_pickle=False);positions={i:j for j,i in enumerate(old['image_indices'])}
        for href in taskmeta['heads']:
            h=bound(href);name=h['context'];c=cap.human_contexts[name];key=task,c['context']
            if key in owners:raise ValueError('Head/context duplicated')
            owners.add(key)
            owner=next(p for p in design['plans'] if p['task']==task and name in p['contexts']);plan=bound(owner['plan'])
            ids=plan['coverage']['image_indices_by_context'][name];slots=[old['slots'][positions[i]] for i in ids]
            if (h['image_indices']!=ids or h['slots']!=slots or h['stream_template']!=old['stream_template']
                    or h['positive_scale95']!=goal['tasks'][task]['visual_connector']['positive_scale95']
                    or h['bin_edges_ticks']!=old['bin_edges_ticks'] or h['mapping_sha256']!=c['mapping_sha256']
                    or h['original_ownTRAIN_signature']!=c['ownTRAIN_signature_sha256']
                    or h['pilot_TRAIN_signature']!=c['pilot_TRAIN_signature_sha256']):raise ValueError('Own head/source/clock/scale/stream identity changed')
            free=[p for p in h['candidates'] if p['point_type']=='free_input_initial'];fixed=[p for p in h['candidates'] if p['point_type']=='fixed_actual_native_input']
            if (len(h['candidates'])!=12 or len(free)!=8 or len(fixed)!=4
                    or {p['parent_initial_point'] for p in free}!={f'race-init-{i:02d}' for i in range(8)}
                    or {p['setting']['bound'] for p in fixed}!={8,32,64,128}
                    or h['full_native_Wang'] is not False or h['human_supervised_connector'] is not True):
                raise ValueError('Eight free-input plus four matched-input own-head settings required')
            for candidate in h['candidates']:
                if candidate['point_type']=='free_input_initial':
                    prior=next(v for v in old['candidates'] if v['id']==candidate['parent_initial_point'])
                else:
                    if candidate['parent_initial_point'] is not None:raise ValueError('Unregistered matched-input parent')
                    bound_value=candidate['setting']['bound']
                    prior=dict(id='fixed-input-bound-'+str(bound_value),unit_point=None,
                        setting=dict(gain=goal['tasks'][task]['reference_candidate']['gain'],contrast=1.,bound=bound_value))
                expected_id='rank1-counter-'+task[0]+'c-'+c['context']+'-'+prior['id']
                if candidate['id']!=expected_id or candidate['setting']!=prior['setting'] or candidate['unit_point']!=prior['unit_point']:
                    raise ValueError('Outcome-adaptive/foreign parameter setting entered the new identity')
                endpoint=candidate['endpoint']
                if bind(endpoint['path'])!=endpoint:raise ValueError('Counter outputs changed')
                rows=[json.loads(s) for s in Path(endpoint['path']).read_text().splitlines() if s.strip()]
                validate_rows(rows,ids,cap.samples['test_noisy'],k,candidate,h)
                lookup={(r['index'],r['repeat']):r for r in rows}
                for at,index in enumerate(ids):
                    for repeat in (0,1,2):
                        row=lookup[index,repeat]
                        if row['mapping_sha256']!=c['mapping_sha256'] or row['head_training_context']!=c['context']:
                            raise ValueError('Another human head entered counter paths')
                        values=scalar_path(cap.arrays[name]['test_noisy'][index],u[repeat,slots[at][repeat]],h['positive_scale95'],candidate['setting'],np.asarray(h['bin_edges_ticks']))
                        for field,value in values.items():
                            if value is None:
                                if row[field] is not None:raise ValueError('Invented missing counter time/confidence')
                            elif field in ('choice','tie','timeout'):
                                if row[field]!=value:raise ValueError('Independent counter event law differs')
                            else:np.testing.assert_allclose(row[field],value,rtol=0,atol=1e-12)
                total+=len(rows);checked.append(dict(task=task,context=c['context'],candidate=candidate['id'],endpoint=endpoint,paths=len(rows),status='verified_scalar_event_replay'))
    if total!=reg['expected_counter_paths'] or owners!={(t,f'source_{i}') for t in ('3class','4class') for i in range(5)}:
        raise ValueError('Complete own-head counter coverage required')
    value=dict(schema='independent_rank1_head_counter_verification_v29',status='verified',bank=bind(bankpath),registration=bank['registration'],checked=checked,
        actual_counter_paths_replayed=total,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_human_fits=0,new_Wang_paths=0,raw_human_outcomes_read=False,held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):value=check(a.bank,a.output)
    print(json.dumps({n:value[n] for n in ('status','actual_counter_paths_replayed','actual_process_seconds')}))
