"""Check whether sparse pilot count grids can attain the fixed human criterion.

Hypothetical finer count grids do not create neural paths or fit parameters.
Final success still requires actual full R10 model outcomes and all criteria.
"""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from collections import Counter
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.observation import balanced_weights,choice_matrix
from behavioral.research.choice_grid import closest_count_distribution


def audit(jobs,human_root,protocol_root,protocol_part,benchmark_root,output):
    jobs,human_root,protocol_root,benchmark_root,output=map(Path,(jobs,human_root,protocol_root,benchmark_root,output))
    if output.exists():raise FileExistsError('Keep count-grid diagnostics immutable')
    manifest=read(jobs);result=dict(schema='human_choice_count_grid_attainability_v1',
        jobs_sha256=sha(jobs),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        code_sha256=sha(__file__),oracle_sha256=sha(ROOT/'behavioral/research/choice_grid.py'),
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),native_outcomes_read=False,
        tasks={},diagnostic_only=True,parameters_fitted=False,new_neural_simulations=0,actual_trials_added=0,
        final_human_criteria_unchanged=True,final_goal_achieved=False,
        interpretation='An optimistic integer-count oracle for each class/noise condition. Its minimum error is a hard finite-grid lower bound, not an expected Monte Carlo error, a real circuit score, a general SNN bound or evidence of good fitting. Finer hypothetical grids are not neural replications.')
    for job in manifest['jobs']:
        task=job['tasks'][0];k=int(task[0]);plan=job['native_plan'];candidate=plan['candidates'][0]['id']
        items=[i for b in plan['batches'] if b['setting']['id']==candidate for i in b['items']
               if i is not None and 'control' not in i and i['noise_level']>0]
        if len(items)!=len({(i['source_id'],i['noise_level']) for i in items}):raise ValueError('Pilot layout is not one real native path per stimulus')
        protocol_path=protocol_root/task/protocol_part/'coarse/comparison.json';binding=read(protocol_path)['binding']
        for name,expected in [('cohort_sha256',result['cohort_sha256']),('trials_sha256',result['trials_sha256'])]:
            if binding[name]!=expected:raise ValueError('Saved human protocol differs')
        if binding['observation_sha256']!=result['observation_sha256']:raise ValueError('Registered choice scoring changed')
        maps=binding['folds'];sources={i['source_id'] for i in items}
        if sources!=set(maps['source']):raise ValueError('Current pilot/source fold layout differs')
        human=[r for r in load_rows(human_root,task) if r['source_id'] in sources]
        classes={r['source_id']:r['true_label_vision'] for r in human}
        if ({(i['source_id'],i['noise_level']) for i in items}!={(r['source_id'],r['noise_level']) for r in human}
                or any(classes[i['source_id']]!=i['label'] for i in items)):
            raise ValueError('Pilot image/class/noise alignment differs from actual human rows')
        if set(maps['subject'])!={r['subject_id'] for r in human} or len(maps['subject'])!=20:raise ValueError('Expected all20 subjects in the saved protocol')
        benchmark=benchmark_root/task/'refined/human_benchmark.json';threshold=read(benchmark)['thresholds_95']['choice_jsd']
        folds=[]
        for kind,mapping in maps.items():
            field='source_id' if kind=='source' else 'subject_id'
            for fold in range(5):
                heldout=[r for r in human if mapping[r[field]]==fold]
                groups,p=choice_matrix(heldout,k,True,balanced_weights(heldout,True))
                layout=[r for r in items if kind=='subject' or mapping[r['source_id']]==fold]
                n=Counter((r['noise_level'],r['label']) for r in layout)
                if set(n)!=set(groups):raise ValueError('Categorical conditions differ')
                grids={str(repeats):[dict(noise=noise,label=label,
                    **closest_count_distribution(p[i],n[noise,label]*repeats)) for i,(noise,label) in enumerate(groups)]
                    for repeats in (1,3,10)}
                folds.append(dict(grouping=kind,fold=fold,human_trials=len(heldout),grids=grids))
        summary={str(repeats):dict(optimistic_cv_choice_lower_bound=float(np.mean([
            np.mean([r['choice_jsd'] for r in f['grids'][str(repeats)]]) for f in folds])),
            fixed_human95_choice_threshold=threshold,hypothetical_native_paths_per_image=repeats,
            newly_simulated_native_paths=0) for repeats in (1,3,10)}
        for row in summary.values():row['even_this_oracle_cannot_reach_final_choice_band']=row['optimistic_cv_choice_lower_bound']>threshold
        result['tasks'][task]=dict(protocol_sha256=sha(protocol_path),benchmark_sha256=sha(benchmark),
            source_images=len(sources),noisy_images=len(items),human_trials=len(human),folds=folds,summary=summary)
    write(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','human-root','protocol-root','benchmark-root','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protocol-part',default='joint-b1');args=parser.parse_args()
    value=audit(args.jobs,args.human_root,args.protocol_root,args.protocol_part,args.benchmark_root,args.output)
    print({task:entry['summary'] for task,entry in value['tasks'].items()})
