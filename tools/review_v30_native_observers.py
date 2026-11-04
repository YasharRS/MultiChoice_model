"""Independently replay matched mean-time LP and primary M1 calibrations."""
from pathlib import Path
import argparse
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.v30_native_behavior_inputs import read,bind,sha
from tools.fit_v30_native_observers import prepared
from tools.review_nmda_charge_observers import verify_one
from tools.kaggle_parallel_vision import write_json


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent matched-report review')
    cpu,tick=time.process_time(),time.monotonic();ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan']['path'])
    if (ledger['status']!='TRAIN_attempts_terminal' or ledger['unfinished_workers'] or ledger['unscheduled_cells']
            or bind(ledger['plan']['path'])!=ledger['plan']):raise ValueError('Live/unresolved or changed observer attempts cannot be reviewed as terminal')
    for n,h in plan['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Bound fitting/review source changed')
    policy,choices,proof,cells,rows,contexts,qualified,needed=prepared(plan['policy']['path'],plan['choices']['path'],plan['choice_review']['path'])
    attempts={a['cell']:a for a in ledger['attempts']}
    if set(attempts)!=set(needed) or len(attempts)!=len(ledger['attempts']):raise ValueError('Every planned fit/failure must be retained')
    verified={}
    for name,a in attempts.items():
        if a['returncode']!=0 or not a['result'] or a['status']!='TRAIN_calibration_locked':
            verified[name]=dict(status='invalid_attempt_preserved_no_valid_score',attempt=a);continue
        context=contexts[cells[name]['task']]
        verified[name]=verify_one(fits/name,a['result'],context['train'],rows[name],context['fold'],int(cells[name]['task'][0]))
    comparisons=[]
    for case in choices['cases']:
        left,right=case['cell'],case['reference_cell']
        if left not in needed or right not in needed:
            comparisons.append(dict(case,status='choice_or_physical_failure_no_reporter_rescue'));continue
        a,b=verified[left],verified[right]
        if a['status']!='verified' or b['status']!='verified':
            comparisons.append(dict(case,status='invalid_reporter_no_valid_joint_score'));continue
        a,b=a['families']['M1'],b['families']['M1']
        comparisons.append(dict(case,status='verified',candidate=a,reference=b,
            candidate_minus_reference=dict(raw={n:a['raw'][n]-b['raw'][n] for n in b['raw']},components={n:a['components'][n]-b['components'][n] for n in b['components']}),
            calibration_does_not_override_choice_failure=not all(case['choice_guards'].values()),
            controlled_ablation_only=case['kind']!='precision_candidate'))
    result=dict(schema='independent_precision_recurrence_ownTRAIN_observer_comparison_v30',status='verified_available_invalid_preserved',
        ledger=bind(fits/'outer_ledger.json'),plan=ledger['plan'],choice_review=plan['choice_review'],verified_cells=verified,comparisons=comparisons,
        no_held_evaluation=True,no_whole_pipeline_or_final_R10_promotion=True,all_prior_costs_retained=True,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(__import__('json').dumps(dict(status=r['status'],comparisons=len(r['comparisons']))))
