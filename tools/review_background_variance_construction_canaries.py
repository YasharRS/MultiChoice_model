"""Independently verify the two real CUDA canaries before the remaining shards."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_background_variance_construction import verify
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file


def review(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every real canary review')
    manifest=json.loads(jobs.read_text());deployment=json.loads(state.read_text())
    if (len(manifest['jobs'])!=2 or {j['tasks'][0] for j in manifest['jobs']}!={'3class','4class'}
            or any(j['native_plan']['coverage']['shard_index']!=0 for j in manifest['jobs'])):
        raise ValueError('Exactly the two original shard0 canaries required')
    output.mkdir();entries=[];eligibility={}
    for job in manifest['jobs']:
        item=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(item)
        if item['status']!='verified':continue
        h=str(job['decision_readout']['threshold_hz']);eligibility[job['tasks'][0]]={}
        for c in job['native_plan']['candidates']:
            eligibility[job['tasks'][0]][c['id']]=bool(item['background_crossings'][c['id']][h]<=1
                and item['preferred_controls'][c['id']][h]['eligible'])
    physics=len(entries)==2 and all(e['status']=='verified' for e in entries)
    useful=physics and len(eligibility)==2 and all(any(v.values()) for v in eligibility.values())
    result=dict(schema='independent_two_task_variance_cuda_canary_review_v29',
        status='verified_useful_to_complete_shards' if useful else 'scientific_controls_ineligible_preserved' if physics else 'incomplete_or_invalid',
        jobs_manifest=str(jobs),jobs_manifest_sha256=sha256_file(jobs),deployment_sha256=sha256_file(state),
        entries=entries,native_control_eligible=eligibility,actual_CUDA_CPU_anchor_concurrency_verified=physics,
        remaining_four_shards_allowed=useful,more_variability_is_not_fit=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'review.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],physics=r['actual_CUDA_CPU_anchor_concurrency_verified'],continue_four=r['remaining_four_shards_allowed'])))
    raise SystemExit(0 if r['actual_CUDA_CPU_anchor_concurrency_verified'] else 2)
