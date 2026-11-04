"""Independent integer-window and contiguous-run review of cached ON endpoints."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.prepare_v30_cached_readouts import bound,inventories,bind,sha,read,cached_inputs,contracts_for
from tools.kaggle_parallel_vision import write_json


def decode_one(counts,clock,policy):
    """Scalar replica, no producer ordering/causal/readout function is called."""
    cumulative=np.cumsum(counts,axis=1,dtype=np.int64)
    window=cumulative.copy();window[:,500:]-=cumulative[:,:-500]
    largest=window.max(axis=0);runner=np.sort(window,axis=0)[-2]
    winner=window.argmax(axis=0)
    gate=50.+policy['gate_fraction']*1000.
    valid=(largest>policy['threshold_hz']*12.)&(largest>runner)&(clock>=gate)
    labels=np.where(valid,winner,-1)
    edges=np.flatnonzero(np.r_[True,labels[1:]!=labels[:-1],True])
    for start,end in zip(edges[:-1],edges[1:]):
        if labels[start]<0 or clock[end-1]-clock[start]+1e-9<50.:continue
        eligible=np.flatnonzero(clock[start:end]-clock[start]+1e-9>=50.)
        at=start+int(eligible[0])
        return dict(choice=int(labels[start]),tie=False,timeout=False,L_s=float((clock[at]-50.)/1000.),
                    gap_hz=float((largest[at]-runner[at])/12.))
    return dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)


def review(preparation,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent raw replay')
    cpu,tick=time.process_time(),time.monotonic();producer=read(preparation)
    if producer['status']!='prepared_independent_replay_required' or producer['human_outcomes_read']:
        raise ValueError('No human fitting or outcome selection belongs in cached neural replay')
    bound(producer['design']);bound(producer['label_free_nominal_review'])
    for name,digest in producer['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen cached replay sources changed')
    _,_,expected=cached_inputs()
    wanted={(task,name) for task,c in expected.items() for name in c['policies']}
    if {(a['task'],a['arm']) for a in producer['arms']}!=wanted or len(producer['arms'])!=4:
        raise ValueError('Exactly the four preregistered readout views are required')
    refs={r['physical_native_path']['ref'] for c in expected.values() for r in c['rows']}
    if producer['contracts']!=contracts_for(refs):raise ValueError('Original exact cached provenance differs')
    lookup=inventories(producer['contracts']);checks=[]
    for arm in producer['arms']:
        context=expected[arm['task']]
        if (arm['policy']!=context['policies'][arm['arm']] or arm['image_indices']!=context['spec']['image_indices']
                or arm['bank']!=context['bank']):raise ValueError('Original policy/source/ownTRAIN support changed')
        originals={(r['index'],r['repeat']):r for r in context['rows']}
        spec=arm['endpoint']
        if bind(spec['path'])!=spec:raise ValueError('Prepared endpoint bytes changed')
        seen=set();groups={}
        with Path(spec['path']).open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);path=row['physical_native_path'];key=path['ref'],path['batch']
                logical=row['index'],row['repeat'];old=originals.get(logical)
                if old is None or logical in seen:raise ValueError('Foreign or duplicated cached actual path')
                if any(row[n]!=old[n] for n in ('task','index','repeat','source_id','label','noise_level','slot','native_seed','setting','physical_native_path')):
                    raise ValueError('Cached original physical source/label/noise/stream alignment changed')
                seen.add(logical);groups.setdefault(key,[]).append(row)
        for key,rows in groups.items():
            inv=lookup[key[0]];prefix=f'human_outputs/batches/batch_{key[1]:04d}/'
            meta=inv.json(prefix+'batch.json');inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:
                counts,clock=z['pool_counts'],z['time_ms']
                for row in rows:
                    actual=decode_one(counts[row['slot']],clock,arm['policy'])
                    for n,v in actual.items():
                        if isinstance(v,float):
                            if row[n] is None or abs(row[n]-v)>1e-10:raise ValueError('Independent causal native time/gap differs')
                        elif row[n]!=v:raise ValueError('Independent native decision/status differs')
        if seen!={(i,r) for i in arm['image_indices'] for r in range(3)}:
            raise ValueError('Missing selected actual R3 path')
        checks.append(dict(task=arm['task'],arm=arm['arm'],endpoint=spec,paths=len(seen),status='verified'))
    result=dict(schema='independent_actual_cached_R3_ON_readout_review_v30',status='verified',preparation=bind(preparation),arms=checks,
        independent_integer_windows_and_contiguous_runs=True,human_outcomes_read=False,new_neural_paths=0,new_human_fits=0,
        protected_best_changed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.preparation,a.output);print(json.dumps(dict(status=r['status'],arms=len(r['arms']))))
