"""Check the newly measured H-baseline repeat0 against the protected real R1."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.fit_pooled_observation import read_native
from behavioral.research.case_locked_readout import require_row_policy
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Frozen baseline proof changed')
    return read(spec['path'])


def replay(bank,output):
    cpu,tick=time.process_time(),time.monotonic();bank,output=Path(bank).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every native replay review')
    b=read(bank)
    if b['status']!='verified' or b['schema']!='protected_K3_incumbent_paired_Wang_R3_bank_v29' or b['native_data_paths']!=810:
        raise ValueError('Complete independently verified actual H native bank required')
    reg=read(ROOT/'research/INCUMBENT_WANG_REFINEMENT_20261103_v29.json');review=bound(reg['original_incumbent_TRAIN_selection']);plan=bound(review['plan'])
    oldcase=next(c for c in plan['cases'].values() if c['context']=='source_0' and c['contrast_fraction']==.25)
    if sha(oldcase['endpoint']['path'])!=oldcase['endpoint']['sha256']:raise ValueError('Protected original native R1 changed')
    original={r['index']:r for r in read_native(oldcase['endpoint']['path']) if r['repeat']==0}
    entry=next(c for c in b['candidates'] if c['candidate']['id']=='incumbent-K3-source0-baseline')
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Actual new H baseline changed')
    rows=[r for r in read_native(entry['endpoint_path']) if r['repeat']==0]
    ids=reg['native_image_indices']
    if len(rows)!=len(ids) or {r['index'] for r in rows}!=set(ids):raise ValueError('Exact baseline pilot coverage required')
    goal=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json');policy=goal['tasks']['3class']['readout']
    fields=('choice','tie','timeout','L_s','gap_hz','native_seed','slot','source_id','label','noise_level')
    for row in rows:
        old=original[row['index']]
        require_row_policy(row,policy);require_row_policy(old,policy)
        if any(row[n]!=old[n] for n in fields):raise ValueError('Same frozen H-baseline no longer replays old R1 endpoint exactly: '+str(row['index']))
        if row['setting']['circuit']!=old['setting']['circuit'] or row['setting']['gain']!=old['setting']['gain']:
            raise ValueError('Physical baseline changed')
        np.testing.assert_allclose(row['input_mean_hz'],old['input_mean_hz'],atol=1e-12,rtol=0)
    result=dict(status='verified_exact_protected_native_R1_baseline_replay',native_bank=bind(bank),original_endpoint=oldcase['endpoint'],
        new_baseline_endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']),
        exact_native_endpoints_replayed=len(rows),expected_original_physical_streams=True,
        exact_fields=list(fields),input_mean_Hz_tolerance=1e-12,new_native_simulations=0,human_rows_read=False,
        whole_pipeline_or_final_R10_claim=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=replay(a.bank,a.output);print(json.dumps(dict(status=r['status'],replayed=r['exact_native_endpoints_replayed'])))
