"""Independently replay every new same-input counter event with scalar loops."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_aware_capsule import EvidenceCapsule
from tools.check_simple_race_control import scalar_path
from tools.kaggle_parallel_vision import write_json


def bound(spec):
    if sha(spec['path']) != spec['sha256']:
        raise ValueError('Bound counter input or output changed')
    return read(spec['path'])


def check(bank_path,output):
    bank_path,output=Path(bank_path).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent scalar review')
    start,cpu=time.monotonic(),time.process_time()
    bank=read(bank_path);reg=bound(bank['registration'])
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered source changed')
    if bank['actual_counter_paths'] != 14580 or len(bank['entries']) != 36:
        raise ValueError('Complete three-head initial control coverage required')
    cap=EvidenceCapsule(Path(reg['capsule']['path']).parent,reg['capsule']['sha256'],'3class',reg['checkpoint_sha256'])
    if sha(cap.root.parent/'coupling_evidence/manifest.json') != reg['extra_manifest']['sha256']:
        raise ValueError('New coupling identity differs')
    jobs=bound(reg['native_jobs']);ids=jobs['jobs'][0]['native_plan']['coverage']['image_indices']
    physical={}
    for job in jobs['jobs']:
        local={}
        for batch in job['native_plan']['batches']:
            if batch['phase'] != 'bounded_coupling_TRAIN_paired_R3_images':
                continue
            for slot,item in enumerate(batch['items']):
                if item is None:
                    continue
                key=(item['index'],item['repeat'])
                if key in local or item['expected_slot'] != slot:
                    raise ValueError('Repeated/misaligned native stream assignment')
                local[key]=(slot,item['source_id'],item['label'],item['noise_level'])
        if set(local) != {(i,r) for i in ids for r in (0,1,2)} or physical and physical != local:
            raise ValueError('Native input pairing differs between the two directions')
        physical=local
    if bank['image_indices'] != ids or bank['positive_scale95'] != cap.cases['source_0']['positive_scale95']:
        raise ValueError('Different inputs or clean TRAIN scale')
    if sha(bank['stream_template']['path']) != bank['stream_template']['sha256']:
        raise ValueError('Counter uniform stream changed')
    u=np.load(bank['stream_template']['path'],allow_pickle=False)
    original=np.random.Generator(np.random.PCG64(np.random.SeedSequence([reg['stream_seed'],3]))).random((3,20,30,3,128))
    np.testing.assert_array_equal(u,original)
    oldbank=bound(reg['original_counter_bank'])
    old=next(bound(t) for t in oldbank['tasks'] if Path(t['path']).parent.name == '3class')
    if bank['stream_template'] != old['stream_template']:
        raise ValueError('Foreign paired counter streams')
    expected_points={p['id']:p['setting'] for p in old['candidates']}
    expected_points.update({'fixed-input-bound-'+str(s['bound']):s for s in reg['fixed_input_settings']})
    expected={(case,point) for case in reg['cases'] for point in expected_points}
    if {(e['evidence_case'],e['point']['id']) for e in bank['entries']} != expected:
        raise ValueError('A head or prospective comparator setting is missing')
    checked=[];total=0;edges=np.rint(np.linspace(500,10500,31)).astype(int)
    for entry in bank['entries']:
        case=entry['evidence_case'];point=entry['point']
        if point['setting'] != expected_points[point['id']] or entry['mapping_sha256'] != cap.cases[case]['mapping_sha256']:
            raise ValueError('Outcome-selected or different head/setting')
        if sha(entry['endpoint']['path']) != entry['endpoint']['sha256']:
            raise ValueError('Measured counter endpoints changed')
        rows=[json.loads(s) for s in Path(entry['endpoint']['path']).read_text().splitlines() if s.strip()]
        lookup={(row['index'],row['repeat']):row for row in rows}
        if len(rows) != 405 or set(lookup) != set(physical):
            raise ValueError('Every actual counter repeat must remain unique')
        for key,row in lookup.items():
            index,repeat=key
            if tuple(row[n] for n in ('slot','source_id','label','noise_level')) != physical[key]:
                raise ValueError('Stimulus/noise/class/slot alignment changed')
            if (row['full_native_Wang'] is not False or row['mapping_sha256'] != entry['mapping_sha256']
                    or row['evidence_case'] != case or row['setting'] != point['setting']
                    or row['CPU_stream_template_sha256'] != bank['stream_template']['sha256']):
                raise ValueError('Misleading comparator identity or random streams')
            raw=cap.arrays[case]['test_noisy'][index]
            actual=scalar_path(raw,u[repeat,row['slot']],bank['positive_scale95'],point['setting'],edges)
            for field,value in actual.items():
                if value is None:
                    if row[field] is not None:
                        raise ValueError('A missing counter endpoint was fabricated')
                elif field in ('choice','tie','timeout'):
                    if row[field] != value:
                        raise ValueError('Scalar counter event law differs')
                else:
                    np.testing.assert_allclose(row[field],value,rtol=0,atol=1e-12)
        total+=len(rows);checked.append(dict(case=case,point=point['id'],endpoint=entry['endpoint'],paths=len(rows)))
        print(json.dumps(dict(phase='independent_scalar_event_replay',models_done=len(checked),models_total=36,paths=total)),flush=True)
    result=dict(schema='independent_bounded_coupling_counter_replay_v29',status='verified',
                bank=dict(path=str(bank_path),sha256=sha(bank_path)),registration=bank['registration'],
                checked=checked,actual_counter_paths_replayed=total,actual_process_seconds=time.process_time()-cpu,
                wall_seconds=time.monotonic()-start,new_Wang_paths=0,new_human_fits=0,
                raw_human_outcomes_read=False,held_evaluation_performed=False,
                human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bank',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        result=check(args.bank,args.output)
    print(json.dumps(dict(status=result['status'],paths=result['actual_counter_paths_replayed'])))
