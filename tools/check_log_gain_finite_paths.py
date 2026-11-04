"""Fixed-seed, equal-R3 sensitivity using ONLY selected actual neural paths.

An analytic mixture averages six measured paths at alpha1. This diagnostic
instead selects exactly one existing measured gain/path for each image/repeat,
so both candidate and reference have three physical paths. There is no search
over seeds, new fit, invented outcome or claim of independent confirmation.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.population_gain_api import BASE,read,bind,sha
from tools.fit_log_population_gain import checked_inputs
from tools.review_log_population_gain import original_rows,matrix
from tools.fit_population_gain import REG as PARENT_REG
from tools.review_native_aware_choices_repair01 import scalar_metrics
from behavioral.research.population_gain_fit import objective
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/LOG_GAIN_EQUAL_PATH_CONTROL_20261104_v30.json'


def gain_draw(index,repeat,alpha):
    literal=f'seed0|log-gain-equal-path-control|{index}|{repeat}'.encode()
    u=int.from_bytes(hashlib.sha256(literal).digest()[:8],'big')/2**64
    return .5 if u<alpha/2 else 2. if u<alpha else 1.


def register():
    if REG.exists():raise FileExistsError('Preserve prospective draw seed and scope')
    proof=BASE/'log_population_gain_TRAIN_review_01.json'
    if read(proof)['status']!='verified':raise ValueError('Completed independent TRAIN fit review required')
    r=dict(schema='postfit_equal_actual_path_count_log_gain_control_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_finite_path_scoring',fit_review=bind(proof),source=bind(__file__),
        rule='SHA256 seed0|log-gain-equal-path-control|imageindex|repeat, first64bits/2^64. f=.5 ifu<alpha/2;f=2 ifu<alpha;else1. Fixed inherited innerTRAIN alpha; no seed selection.',
        actual_support='Exactly one already measured component path per image/repeat; all150pilotimages,R3 each, same seed/physicalslot as reference. Equal450actual paths per arm, no analytical averaging across gaincomponents per repeat.',
        role='Finite-path MonteCarlo sensitivity of the pooled gain law. Not independent whole-head or outer-held confirmation, not proof of persistence. Different potential trial/person dependence cannot be identified here.',
        decision='Original five nonworse guards and >=5% conditional-inner loss improvement still apply as a readiness check; no criterion relaxation or seed retry. Negative result preserved, no automatic scientific retry.',
        next='If supported, prospectively lock full-ownTRAIN native confirmation including constant arithmetic-mean gain20 versus variablegain(.5,2) and exactreference16; same actual-path support. No time/confidence rescue before native-choice eligibility.',
        new_native_paths=0,new_human_fits=0,goal_complete=False)
    write_json(REG,r);return r


def audit(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Do not repeat fixed-seed control')
    cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    if reg['source']!=bind(__file__):raise ValueError('Prospective source changed')
    proof=read(reg['fit_review']['path'])
    if bind(reg['fit_review']['path'])!=reg['fit_review']:raise ValueError('Reviewed weights changed')
    saved=read(proof['producer']['path']);policy,c=checked_inputs();k=c['k'];margins=c['fold']['human_human_margins']
    protocol=read(read(PARENT_REG)['protocol']['path']);rows=original_rows(protocol,'3class',set(c['source_fold']),c['fold'])
    table={g:{(r['index'],r['repeat']):r for r in rr} for g,rr in c['paths'].items()}
    selected=[];draws=[]
    for ref in c['paths'][1.]:
        inner=c['source_fold'][ref['source_id']];alpha=saved['folds'][inner]['fit']['alpha']
        fraction=gain_draw(ref['index'],ref['repeat'],alpha);row=table[fraction][ref['index'],ref['repeat']]
        if any(row[n]!=ref[n] for n in ('slot','source_id','label','noise_level','native_seed')):raise ValueError('Physical paired stream differs')
        selected.append(row);draws.append(dict(index=ref['index'],repeat=ref['repeat'],fraction=fraction,alpha=alpha,physical_native_path=row['physical_native_path']))
    if len(selected)!=450 or len({tuple(r['physical_native_path'][n] for n in ('ref','version','batch','slot','seed')) for r in selected})!=450:
        raise ValueError('Exactly450distinct real chosen paths required')
    array=lambda m:np.asarray([m[g] for g in sorted(m)])
    h=matrix(rows,True,k);candidate=matrix(selected,False,k);reference=matrix(c['paths'][1.],False,k)
    a,b=scalar_metrics(h,candidate,k),scalar_metrics(h,reference,k)
    guards={n:a[n]<=b[n]+1e-12 for n in policy['choice_guards']}
    cv=[]
    for inner in range(5):
        ss={s for s,f in c['source_fold'].items() if f==inner}
        hh=matrix([r for r in rows if r['source_id'] in ss],True,k)
        cc=matrix([r for r in selected if r['source_id'] in ss],False,k)
        rr=matrix([r for r in c['paths'][1.] if r['source_id'] in ss],False,k)
        cv.append(dict(inner=inner,candidate_loss=objective(array(hh),array(cc),k,margins),reference_loss=objective(array(hh),array(rr),k,margins)))
    score=np.mean([r['candidate_loss'] for r in cv]);baseline=np.mean([r['reference_loss'] for r in cv]);gain=float((baseline-score)/baseline)
    improved=sum(r['candidate_loss']<r['reference_loss']-1e-12 for r in cv)
    result=dict(schema='equal_R3_measured_log_gain_path_sensitivity_v30',status='diagnostic_complete_not_acceptance',
        recorded_at=datetime.now(timezone.utc).isoformat(),registration=bind(REG),candidate_metrics=a,reference_metrics=b,
        choice_guards=guards,conditional_inner_folds=cv,conditional_choice_loss_improvement=gain,improved_folds=improved,
        readiness_check_pass=bool(all(guards.values()) and gain>=.05 and improved>=3),
        selected_actual_paths=draws,actual_paths_per_arm=450,neural_repetitions_per_image=3,
        no_seed_selection=True,no_analytical_component_averaging_per_repeat=True,new_native_paths=0,new_human_fits=0,
        new_observer_fits=0,held_evaluation_performed=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();r=register() if a.register else audit(a.output)
    print(json.dumps({n:r[n] for n in ('status','candidate_metrics','reference_metrics','choice_guards','conditional_choice_loss_improvement','readiness_check_pass') if n in r}))
