"""Independent disjoint union; cached trajectories are never new repetitions."""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import DESIGN,read,sha,bind
from tools.kaggle_parallel_vision import write_json


def assemble(complement,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every coverage confirmation')
    cpu,tick=time.process_time(),time.monotonic();design,bank=read(DESIGN),read(complement)
    if (bank['status']!='verified' or bank['schema']!='verified_sensory_precision_complementary_K3_image_R3_v30'
            or bank['native_data_paths']!=810 or bank['design']!=bind(DESIGN) or len(bank['candidates'])!=3):
        raise ValueError('Three complete independently verified complementary native shards required')
    pilot=read(design['cached_candidate_bank']['path'])
    if bind(design['cached_candidate_bank']['path'])!=design['cached_candidate_bank'] or pilot['status']!='verified':raise ValueError('Original pilot native proof changed')
    cached=next(c for c in pilot['candidates'] if c['task']=='3class' and c['sensory_event_scale']==2.5)
    points=[cached,*bank['candidates']];allrows=[];seen=set();physical=set();proofs=[]
    for index,entry in enumerate(points):
        if entry['candidate']!=design['frozen_candidate'] or not entry['readout_eligible']:raise ValueError('Model or control eligibility differs')
        path=Path(entry['endpoint_path'])
        if sha(path)!=entry['endpoint_sha256']:raise ValueError('Native endpoint bytes changed')
        values=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        expected=set(design['cached_pilot_image_indices'] if index==0 else entry['image_indices'])
        local=set()
        for row in values:
            key=row['index'],row['repeat'];p=row['physical_native_path'];actual=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            if (key in seen or actual in physical or row['index'] not in expected or row['repeat'] not in range(3)
                    or row['setting']!=design['frozen_candidate'] or row['split']!='test_noisy'
                    or p['seed']!=2026110201 or p['version']!=1 or p['slot']!=row['slot']):
                raise ValueError('Actual model/source/stream/coverage duplicate or mismatch')
            seen.add(key);local.add(key);physical.add(actual);allrows.append(dict(row,reused_cached_path=index==0))
        if local!={(i,r) for i in expected for r in range(3)}:raise ValueError('A candidate source shard is incomplete')
        proofs.append(dict(endpoint=bind(path),cached=index==0,native_paths=len(values)))
    if seen!={(i,r) for i in design['all_full_TRAIN_image_indices'] for r in range(3)} or len(seen)!=1260:
        raise ValueError('All420ownTRAIN images with actualR3 are required')
    output.mkdir(parents=True);path=output/'a2p5_full_TRAIN_endpoints.jsonl'
    with path.open('x',encoding='utf-8') as f:
        for row in sorted(allrows,key=lambda r:(r['index'],r['repeat'])):f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    result=dict(schema='verified_full_original_ownTRAIN_K3_sensory_a2p5_R3_union_v30',status='verified',registration=bind(DESIGN),
        complementary_native_bank=bind(complement),cached_pilot_bank=design['cached_candidate_bank'],source_proofs=proofs,
        candidate=design['frozen_candidate'],endpoint=bind(path),image_indices=design['all_full_TRAIN_image_indices'],
        native_data_paths=1260,new_actual_paths=810,reused_cached_paths=450,readout_eligible=True,
        cached_reference_bank=design['cached_reference_bank'],full_ownTRAIN_coverage=True,full_presented_stimulus_coverage=False,
        final_R10_confirmation=False,held_human_outcomes_used=False,new_human_fits=0,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--complement',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=assemble(a.complement,a.output);print(json.dumps(dict(status=r['status'],full_actual_paths=1260)))
