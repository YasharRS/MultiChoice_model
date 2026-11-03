"""Prove disjoint cached/new native R3 support for both full-ownTRAIN points."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from copy import deepcopy
from pathlib import Path
import argparse,json,time,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from behavioral.research.nmda_train_confirmation_plan import candidate,NATIVE_SEED,physical_reference
from behavioral.research.case_locked_readout import require_row_policy
from tools.nmda_train_confirmation_api import DESIGN,read,sha,bind
from tools.preflight_nmda_train_confirmation import reference_streams
from tools.kaggle_parallel_vision import write_json


def load_rows(entry):
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Preserved endpoint bytes changed')
    with Path(entry['endpoint_path']).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def canonical_setting(setting):
    result=deepcopy(setting)
    if 'nmda_conductance_scale' not in result['circuit']:
        result=physical_reference(result)
    result.pop('id')
    return result


def assemble(bank,output):
    cpu,tick=time.process_time(),time.monotonic();bank,output=Path(bank).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent union review')
    design=read(DESIGN);new=read(bank)
    if new['status']!='verified' or new['design']!=bind(DESIGN) or new['native_data_paths']!=1710:
        raise ValueError('Complete independently verified complementary bank required')
    jobs=read(new['jobs_manifest']['path'])['jobs'];policy=jobs[0]['decision_readout']
    if any(j['decision_readout']!=policy for j in jobs):raise ValueError('Locked reporting policy changed across shards')
    cached={}
    for point,key in [('100','cached_H100_bank'),('75','cached_H75_bank')]:
        spec=design[key]
        if bind(spec['path'])!=spec:raise ValueError('Original reviewed cached bank changed')
        old=read(spec['path'])
        if old['status']!='verified':raise ValueError('Only verified cached banks may be reused')
        possible=[c for c in old['candidates'] if c['task']=='3class'
            and c['candidate']['evidence_case']=='coupling_positive'
            and c['candidate']['circuit']['tau_nmda_ms']==float(point)]
        if len(possible)!=1:raise ValueError('One preregistered old head/point is required')
        cached[point]=possible[0]
    streams=reference_streams(design);full=set(design['all_full_TRAIN_image_indices'])
    pilot=set(design['cached_pilot_image_indices']);all_physical=set();results=[]
    base=jobs[0]['native_plan']['fixed_link_candidate']
    output.mkdir(parents=True)
    for point in ('100','75'):
        target=candidate(base,point);expected_setting=canonical_setting(target)
        shards=[c for c in new['candidates'] if c['point']==point]
        if len(shards)!=3:raise ValueError('All three complementary shards per point required')
        entries=[cached[point],*shards];seen=set();rows=[];physical=set();source_proofs=[]
        for n,entry in enumerate(entries):
            if canonical_setting(entry['candidate'])!=expected_setting:
                raise ValueError('Cache/new point differs in head, scale, input or recurrent parameters')
            values=load_rows(entry);support=pilot if n==0 else set(entry['image_indices'])
            if len(values)!=3*len(support):raise ValueError('Truncated cached or complementary R3 support')
            for r in values:
                key=r['index'],r['repeat'];path=r['physical_native_path']
                actual=tuple(path[k] for k in ('ref','version','batch','slot','seed'))
                if (key in seen or r['index'] not in support or r['repeat'] not in range(3)
                        or canonical_setting(r['setting'])!=expected_setting
                        or r['split']!='test_noisy' or path['version']!=1
                        or path['seed']!=NATIVE_SEED or path['slot']!=r['slot']
                        or (r['slot'],r['source_id'],r['label'],r['noise_level'],r['native_seed'])!=streams[key]
                        or actual in physical or actual in all_physical):
                    raise ValueError('Duplicated path or changed actual native model/random stream/source alignment')
                require_row_policy(r,policy);seen.add(key);physical.add(actual);all_physical.add(actual)
                # Preserve original candidate/setting/physical path verbatim; the
                # extra comparison label never claims a new independent path.
                rows.append(dict(r,comparison_point=point,reused_cached_path=n==0))
            source_proofs.append(dict(endpoint_path=entry['endpoint_path'],endpoint_sha256=entry['endpoint_sha256'],
                native_paths=len(values),cached=n==0,readout_eligible=entry['readout_eligible']))
        if seen!={(i,r) for i in full for r in range(3)} or len(rows)!=1260:
            raise ValueError('All420 original ownTRAIN images need three actual streams each')
        destination=output/('H'+point+'_full_TRAIN_endpoints.jsonl')
        with destination.open('x',encoding='utf-8') as stream:
            for row in sorted(rows,key=lambda r:(r['index'],r['repeat'])):
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        results.append(dict(task='3class',context='source_0',point=point,candidate=target,
            endpoint_path=str(destination),endpoint_sha256=sha(destination),native_paths=1260,
            image_indices=sorted(full),native_repeats_per_image=3,
            readout_eligible=all(e['readout_eligible'] for e in entries),source_proofs=source_proofs,
            reused_cached_paths=405,new_paths=855,full_ownTRAIN_coverage=True,
            full_presented_stimulus_coverage=False,final_R10_confirmation=False))
    result=dict(schema='independent_full_ownTRAIN_NMDA_cached_complement_union_v29',status='verified',
        registration=bind(DESIGN),complement_bank=bind(bank),candidates=results,native_data_paths=2520,
        new_native_paths=1710,reused_cached_paths=810,all420_ownTRAIN_images_per_point=True,
        original_candidate_ids_and_physical_paths_preserved=True,held_human_outcomes_used=False,
        new_human_fits=0,best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,
        goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=assemble(a.bank,a.output);print(json.dumps(dict(status=r['status'],native_paths=r['native_data_paths'])))
