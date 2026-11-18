"""Read-only repeat-noise and tradeoff review; no new fits or GPU calls."""
import hashlib, importlib.util, json, math, os, statistics, sys
from datetime import datetime, timezone
from pathlib import Path

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO))
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock

def pin(p):
    p=Path(p).resolve(); b=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))

def main():
    destination=IND/'W0_GP_actual_repeat_noise_review_01.json'
    assert not destination.exists()
    source=IND/'review_actual_W0_jointLP02_intrinsic_R3_02.py'
    spec=importlib.util.spec_from_file_location('_read_W0_noise',source)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    reviewpath=IND/'actual_W0_post_R3_GP_R1_review_01.json'
    review=m.read(reviewpath);history=m.checked(review['history'])
    lock=m.checked(history['bridge_lock']);target=m.checked(lock['target'])
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        summaries=[]
        for record in history['records']:
            if record['repeat_ids']!=[0,1,2]:continue
            rows=m.checked(record['endpoints'])
            scores=[m.manual_score(target,[r for r in rows if r['repeat']==rep],lock['DT_offset_s']) for rep in (0,1,2)]
            summaries.append(dict(id=record['id'],coordinates=record['coordinates'],endpoints=record['endpoints'],
                J=m.stats([r['J'] for r in scores]),
                metrics={name:m.stats([r['metrics'][name] for r in scores]) for name in scores[0]['metrics']}))
        baseline=next(r for r in summaries if not any(r['coordinates']))
        pairs=[]
        for receipt in m.read(review['generated_R3_request_not_launched']['path'])['diagnostics']['actual_R3_reviews']:
            previous=m.checked(receipt)
            pairs.append(dict(source=receipt,parameters=previous['intrinsic_parameters'],paired_J=previous['paired_J'],paired_guards=previous['paired_guards']))
        comparisons=[]
        for name,delta in review['guard_deltas'].items():
            absolute_SD=baseline['metrics'][name]['SD']
            paired_SDs=[r['paired_guards'][name]['SD'] for r in pairs]
            comparisons.append(dict(guard=name,new_GP_R1_delta=delta,baseline_R3_SD=absolute_SD,
                delta_over_baseline_SD=delta/absolute_SD if absolute_SD else None,
                observed_other_parameter_paired_SDs=paired_SDs,
                delta_over_max_old_paired_SD=delta/max(paired_SDs) if max(paired_SDs) else None))
    result=dict(schema='actual_W0_GP_repeat_noise_review_v1',created_at=datetime.now(timezone.utc).isoformat(),
        source=pin(__file__),scalar_method=pin(source),independent_R1_review=pin(reviewpath),history=review['history'],
        absolute_R3_repeat_summaries=summaries,previous_paired_R3_variability=pairs,new_GP_R1_guard_comparison=comparisons,
        scope='W0 observed single-masterseed rotated-slot streams. Other parameter paired SDs are descriptive guides, not confidence intervals or predictive guarantees for this GP point.',
        no_fit=True,no_new_native_run=True,no_API=True,accepted=False)
    with destination.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(destination),comparisons=comparisons),allow_nan=False))

if __name__=='__main__':main()
