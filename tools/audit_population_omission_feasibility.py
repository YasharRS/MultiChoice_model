"""Post-result algebraic omission feasibility; no new fit or human target read."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import BASE,read,bind
from tools.kaggle_parallel_vision import write_json


def audit(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve omission-scope evidence')
    proof=read(BASE/'population_gain_TRAIN_review_01.json');model=read(proof['producer']['path'])
    if proof['status']!='verified' or bind(proof['producer']['path'])!=proof['producer']:
        raise ValueError('Exact completed primary fit and independent review required')
    tasks={}
    for task,saved in model['tasks'].items():
        rows={}
        for fraction,spec in saved['endpoints'].items():
            if bind(spec['path'])!=spec:raise ValueError('Actual neural endpoint changed')
            rows[float(fraction)]=[json.loads(line) for line in Path(spec['path']).read_text().splitlines()]
        contexts=[]
        for inner in list(range(5))+['full_pilot']:
            subsets={f:[r for r in v if inner=='full_pilot' or saved['source_folds'][r['source_id']]!=inner] for f,v in rows.items()}
            rates={f:sum(r['timeout'] for r in v)/len(v) for f,v in subsets.items()}
            baseline=rates[1.]
            values={'arithmetic_mean_moderate':2*rates[.5]/3+rates[2.]/3,
                    'arithmetic_mean_wide':4*rates[.25]/7+3*rates[2.]/7,
                    'log_symmetric_proposal':(rates[.5]+rates[2.])/2}
            contexts.append(dict(inner_TRAIN=inner,actual_timeout_by_gain={str(f):x for f,x in rates.items()},
                endpoint_timeout=values,
                positive_full_spread_nonworse={name:value<=baseline+1e-12 for name,value in values.items()},
                reference_timeout=baseline,
                interpretation='Endpoint delta is the slope of timeout probability versus mixture mass. A positive slope forbids a meaningful positive mass under the unchanged omission guard.'))
        tasks[task]=contexts
    result=dict(schema='post_result_native_only_population_omission_feasibility_v30',status='algebraic_scope_audit_complete',
        original_choice_review=bind(BASE/'population_gain_TRAIN_review_01.json'),tasks=tasks,
        proposed_log_symmetric_law='Weights(alpha/2,1-alpha,alpha/2) on gains(.5,1,2),geometricmean1,arithmeticmean1+alpha/4; scientifically different from fixedarithmeticmean. Not fitted or accepted by this audit.',
        limits='Only omission feasibility; does not establish better choice,bias,confidence,time or MCprecision. No new criterion or retrospective acceptance relaxation.',
        human_targets_read=False,new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output,result)
    print(json.dumps({t:[(r['inner_TRAIN'],r['positive_full_spread_nonworse']) for r in rr] for t,rr in tasks.items()}))


if __name__=='__main__':audit(BASE/'population_omission_feasibility_01.json')
