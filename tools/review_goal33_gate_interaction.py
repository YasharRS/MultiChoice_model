"""Independent contiguous-run/count replay of the two fixed gate0 views."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import bound,bind,own_rows
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.review_protected_cached_readouts_float64 import decode
from tools.review_goal33_choice_envelope import pooled
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json


def review(producer,output):
    if Path(output).exists():raise FileExistsError('Preserve independent reviews')
    cpu,tick=time.process_time(),time.monotonic();saved=bound(bind(producer));reg=bound(saved['registration'])
    objective=bound(reg['objective']);protocol=bound(objective['protocol']);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    data=protocol['dataset']
    if bind(data['trials_path'])['sha256']!=data['trials_sha256']:raise ValueError('Original human bytes changed')
    train=own_rows(data['trials_path'],'3class',fold);human=pooled(train,3,True);cases=[]
    score=bound(reg['measurement'])
    for case in saved['cases']:
        proof=next(p for p in saved['provenance'] if p['arm']==case['arm']);bank=bound(proof['original_bank'])
        manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state']);inventory=bound(proof['inventory'])
        job=next(j for j in manifest['jobs'] if j['job']==inventory['job']);run=Path(bank['terminal_state']['path']).parent
        inv=WindowsArtifactInventory(proof['inventory']['path'],job,terminal['jobs'][job['job']],run)
        if case['new_policy']!=dict(job['decision_readout'],gate_fraction=0.):raise ValueError('Unregistered policy')
        spec=case.get('derived_ENDPOINTS_not_new_repetitions');rows=[] if spec is None else [json.loads(x) for x in Path(spec['path']).read_text().splitlines()]
        if spec is not None and bind(spec['path'])!=spec:raise ValueError('Derived rows changed')
        old_spec=score['candidate_endpoint'] if case['arm']=='candidate' else score['reference_endpoint']
        if bind(old_spec['path'])!=old_spec:raise ValueError('Original native endpoint changed')
        old={r['index']:r for r in map(json.loads,Path(old_spec['path']).read_text().splitlines()) if r['source_id'] in set(fold['train_ids'])}
        if rows and ({r['index'] for r in rows}!=set(old) or len(rows)!=420):raise ValueError('Original TRAIN coverage changed')
        for r in rows:
            if any(r[n]!=old[r['index']][n] for n in ('source_id','label','noise_level','slot','native_seed','physical_native_path','setting','repeat')):
                raise ValueError('An alternative readout became a new input/path/repetition')
        bybatch={}
        for r in rows:bybatch.setdefault(r['batch'],[]).append(r)
        background=[];preferred=[];checked=0
        for b in job['native_plan']['batches']:
            control=(b['phase'] in ('background_control','rotating_control')
                and b['setting']['id']==job['native_plan']['candidates'][0]['id'])
            if not control and b['index'] not in bybatch:continue
            prefix=f"human_outputs/batches/batch_{b['index']:04d}/";meta=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:counts=z['pool_counts'];clock=z['time_ms']
            if control:
                for slot,item in enumerate(meta['items']):
                    if item is None:continue
                    r=decode(counts[slot],clock,case['new_policy'])
                    if b['phase']=='background_control':background.append(r)
                    elif item.get('control')=='preferred':preferred.append(dict(r,preferred=item['preferred']))
            else:
                for r in bybatch[b['index']]:
                    got=decode(counts[r['slot']],clock,case['new_policy'])
                    for name,value in got.items():
                        if isinstance(value,float):
                            if r[name] is None or abs(r[name]-value)>1e-10:raise ValueError('Float64 scalar readout mismatch')
                        elif r[name]!=value:raise ValueError('Scalar choice/status mismatch')
                    checked+=1
        crossings=sum(not r['timeout'] for r in background);unique=sum(r['choice']>=0 for r in preferred)/len(preferred)
        accuracy=sum(r['choice']==r['preferred'] for r in preferred)/len(preferred)
        recall=[sum(r['choice']==c for r in preferred if r['preferred']==c)/sum(r['preferred']==c for r in preferred) for c in range(3)]
        eligible=len(background)==20 and crossings<=1 and unique>=.5 and accuracy>1/3 and min(recall)>0
        if crossings!=case['controls']['background_crossings'] or eligible!=case['native_control_eligible']:raise ValueError('Actual control gate changed')
        if eligible:
            m=scalar_metrics(human,pooled(rows,3,False),3)
            for name,v in m.items():
                if abs(v-case['new_metrics'][name])>1e-12:raise ValueError('Independent TRAIN metric mismatch')
            qualified=all(m[n]<=ref[n]+1e-12 for ref in (case['old_metrics'],next(c['old_metrics'] for c in saved['cases'] if c['arm']=='reference')) for n in m)
            if qualified!=case['qualifies_for_matched_observation_fit']:raise ValueError('Original choice guards altered')
        elif case['new_metrics'] is not None:raise ValueError('Invalid controls received scores')
        cases.append(dict(arm=case['arm'],actual_unique_R1_paths_redecoded=checked,native_control_eligible=eligible,
            qualifies_for_observation_fit=case['qualifies_for_matched_observation_fit']))
    result=dict(schema='independent_fixed_K3_gate_interaction_review_v1',status='verified',producer=bind(producer),source=bind(__file__),
        scalar_decoder_source=bind(Path(sys.modules[decode.__module__].__file__)),cases=cases,human_TRAIN_rows_recounted=len(train),
        new_fits=0,new_neural_paths=0,extra_independent_repetitions=0,held_human_outcomes_read=False,
        numerical_or_scientific_acceptance_changed=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=review(a.producer,a.output);print(json.dumps(dict(status=v['status'],cases=v['cases'])))
