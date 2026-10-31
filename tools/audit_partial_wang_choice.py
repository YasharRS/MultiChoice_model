"""Bound the best possible final choice score from actual preserved partial paths.

Never fit a human report layer, invent responses, or stop a job. This audit can
support a manual decision not to launch another unchanged confirmation shard.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from collections import Counter
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import balanced_weights,choice_matrix
from behavioral.research.partial_choice import best_completion
from behavioral.research.study import folds


def audit(jobs,proof,human_root,task,protocol,benchmark,output,final_repeats=(10,20)):
    jobs,proof,human_root,protocol,benchmark,output=map(Path,(jobs,proof,human_root,protocol,benchmark,output))
    if output.exists():raise FileExistsError('Keep partial completion audits immutable')
    manifest=read(jobs);native=read(proof);entry=next(e for e in native['jobs'] if e['task']==task)
    job=next(j for j in manifest['jobs'] if j['kernel_slug']==entry['ref']);plan=job['native_plan'];coverage=plan['coverage'];k=int(task[0])
    if (native['schema']!='robust_wang_verified_bank_v1' or native['status']!='verified'
            or native['jobs_manifest_sha256']!=sha(jobs) or entry['status']!='verified' or entry['version']!=1
            or plan['stage']!='robust_subset_repeated' or entry['plan_sha256']!=plan['plan_sha256']
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256']
            or sha(job['bundle_path'])!=entry['source_bundle_sha256']
            or native['cohort_sha256']!=sha(human_root/'cohort.json')):
        raise ValueError('Actual preserved, independently verified subset paths are required')
    state_root=proof.parent.parent;inventory=state_root/'artifact_inventory'/(job['job']+'.json')
    if sha(inventory)!=entry['inventory_sha256'] or not read(inventory)['backup_complete']:raise ValueError('Preserved exact-version inventory changed')
    if job.get('native_execution') and entry.get('parallel_native_verification',{}).get('status')!='verified':raise ValueError('Actual image replay has not passed independent validation')
    sources=set(coverage['source_ids']);human=[r for r in load_rows(human_root,task) if r['source_id'] in sources]
    maps={kind:folds(human,kind) for kind in ('source','subject')};binding=read(protocol)['binding']
    if (maps!=binding['folds'] or binding['cohort_sha256']!=sha(human_root/'cohort.json')
            or binding['trials_sha256']!=sha(human_root/'trials.csv')
            or binding['observation_sha256']!=sha(ROOT/'behavioral/pilot/observation.py')):
        raise ValueError('Actual registered human scoring folds differ')
    rows=[r for r in read_endpoints(entry['endpoint_path']) if r['phase']=='subset_repeated_evaluation']
    expected={}
    for b in plan['batches'][2:]:
        for slot,item in enumerate(b['items']):
            if item is not None:expected[item['source_id'],float(item['noise_level']),item['repeat']]=(slot,item['label'])
    seen=set()
    for r in rows:
        key=r['source_id'],float(r['noise_level']),r['repeat'];p=r['physical_native_path']
        if (key not in expected or key in seen or expected[key]!=(r['slot'],r['label'])
                or r['candidate']!=plan['candidates'][0]['id'] or r['native_seed']!=job['native_seed']
                or p['seed']!=job['native_seed'] or p['ref']!=job['kernel_slug'] or p['version']!=1
                or p['slot']!=r['slot'] or p['batch']!=r['batch']):raise ValueError('Actual native response/path alignment changed')
        seen.add(key)
    if seen!=set(expected):raise ValueError('Partial shard is not fully preserved/verified')
    per_image=Counter((r['source_id'],float(r['noise_level'])) for r in rows)
    limits=read(benchmark)['thresholds_95'];records=[]
    for kind,mapping in maps.items():
        field='source_id' if kind=='source' else 'subject_id'
        for number in range(5):
            held=[r for r in human if mapping[r[field]]==number]
            groups,p=choice_matrix(held,k,True,balanced_weights(held,True))
            observed=[r for r in rows if kind=='subject' or mapping[r['source_id']]==number]
            images={(r['source_id'],float(r['noise_level'])):r['true_label_vision'] for r in held}
            n=Counter((noise,label) for (_,noise),label in images.items());values={}
            for repeats in final_repeats:
                if type(repeats) is not int or not coverage['native_repeats_per_image']<=repeats<=20:raise ValueError('Explicit10-to20-path completion horizon required')
                conditions=[]
                for i,group in enumerate(groups):
                    counts=np.zeros(k+2,dtype=int)
                    for r in observed:
                        if (float(r['noise_level']),r['label'])!=group:continue
                        category=r['choice'] if r['choice']>=0 else k if r['tie'] else k+1;counts[category]+=1
                    conditions.append(dict(noise_level=group[0],label=group[1],
                        **best_completion(p[i],counts,n[group]*repeats)))
                values[str(repeats)]=conditions
            records.append(dict(grouping=kind,fold=number,human_trials=len(held),actual_native_paths=len(observed),horizons=values))
    summary={str(repeats):dict(final_paths_per_image=repeats,
        optimistic_final_cv_choice_lower_bound=float(np.mean([np.mean([c['optimistic_choice_lower_bound'] for c in r['horizons'][str(repeats)]]) for r in records])),
        unchanged_human_choice_bound=limits['choice_jsd']) for repeats in final_repeats}
    for value in summary.values():value['cannot_reach_choice_band_at_this_horizon']=value['optimistic_final_cv_choice_lower_bound']>value['unchanged_human_choice_bound']
    result=dict(schema='conditional_native_choice_completion_audit_v1',status='verified',task=task,
        source_proof_sha256=sha(proof),jobs_sha256=sha(jobs),protocol_sha256=sha(protocol),benchmark_sha256=sha(benchmark),
        oracle_sha256=sha(ROOT/'behavioral/research/partial_choice.py'),actual_noisy_native_paths=len(rows),
        actual_paths_per_image_range=[min(per_image.values()),max(per_image.values())],summary=summary,folds=records,
        new_neural_paths=0,hypothetical_counts_are_not_predictions=True,human_bounds_changed=False,
        human_fit_complete=False,goal_complete=False,
        scope='Optimistic finite-sampling futility bound conditional on observed native outcomes. No claim about the infinite-sample circuit distribution, a new population, time/confidence fitting or general SNN information.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','proof','human-root','protocol','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--final-repeats',type=int,nargs='+',default=[10,20])
    a=p.parse_args();value=audit(a.jobs,a.proof,a.human_root,a.task,a.protocol,a.benchmark,a.output,a.final_repeats);print(json.dumps(value['summary']))
