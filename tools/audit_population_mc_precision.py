"""Post-review Monte Carlo sensitivity, not a replacement acceptance endpoint.

An analytic gain mixture uses several conditional simulations per image while
the cached reference has R3. Removing within-repeat diagonal products gives a
U-style Brier comparison for fixed weights. Here fitted weights, reused random
streams across images and prior human-head learning prevent claiming unbiased
performance of the whole adaptive procedure. No bootstrap/p-value is implied.
"""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from datetime import datetime,timezone
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.population_gain_api import read,bind,sha,BASE
from tools.fit_population_gain import inputs
from behavioral.research.population_gain_plan import population_weights
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/POPULATION_GAIN_MC_SENSITIVITY_20261104_v30.json'


def brier_parts(z,h):
    z,h=np.asarray(z,float),np.asarray(h,float)
    if z.ndim!=2 or z.shape[0]!=3 or h.shape!=(z.shape[1],) or not np.allclose(z.sum(1),1.) or not np.isclose(h.sum(),1.):
        raise ValueError('Three actual independent-repeat conditional predictions and original human response distribution required')
    mean=z.mean(0);cross=float((np.sum(z.sum(0)**2)-np.sum(z*z))/6)
    linear=2*float(mean@h)
    return dict(naive=float(mean@mean-linear),off_diagonal=cross-linear,
                per_repeat_pair=[float(z[a]@z[b]-(z[a]+z[b])@h) for a,b in combinations(range(3),2)])


def register():
    if REG.exists():raise FileExistsError('Preserve precision-audit registration')
    path=BASE/'population_gain_TRAIN_review_01.json';proof=read(path)
    if proof['status']!='verified':raise ValueError('Original registered screen and independent review must finish first')
    result=dict(schema='post_primary_review_population_MC_sensitivity_design_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='post_result_diagnostic_registered_before_its_computation',choice_review=bind(path),producer=proof['producer'],
        source=bind(__file__),hypothesis='Part of apparent mixture gain may be lower MonteCarlo estimation error from stratifying over several gain components versus only3reference trajectories/image.',
        method='Reuse the frozen owninnerTRAIN fitted weights, score each innerheld image. Compare naive Brier and off-diagonal native-repeat-product Brier differences. Exclude within-repeat crossproducts so paired CRN across gaincomponents are retained correctly.',
        outputs='Both registered families/alltasks, all three native-repeat pairs, original full pilot support; no new fitting, trajectory generation, bootstrap or p-value.',
        limitations='For genuinely fixed independent parameters/replicates the off-diagonal moment removes the usual diagonal MonteCarlo self-product bias. The current adaptive/CRN-reused/head-trained pipeline is not an unbiased independent-validation estimate. This diagnostic cannot replace matched actual-reference repetition precision or original5source+5subject tests.',
        safeguards='Original JSD/accuracy/bias/tie/timeout criteria, noimage fairness and rejection remain unchanged regardless of diagnostic direction.',
        new_human_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result


def audit(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every MC diagnostic')
    tick,cpu=time.monotonic(),time.process_time();reg=read(REG)
    if bind(__file__)!=reg['source']:raise ValueError('Registered diagnostic source changed')
    proof=read(reg['choice_review']['path'])
    if bind(reg['choice_review']['path'])!=reg['choice_review'] or bind(reg['producer']['path'])!=reg['producer']:
        raise ValueError('Frozen primary model/weights review changed')
    producer=read(reg['producer']['path']);policy,tasks=inputs(proof['native_bank']['path']);results={}
    for task,c in tasks.items():
        k=c['k'];human=defaultdict(list)
        for r in c['train']:human[r['source_id'],float(r['noise_level'])].append(r)
        paths={}
        for gain,rows in c['paths'].items():
            table={}
            for r in rows:
                key=r['source_id'],float(r['noise_level']),r['repeat']
                if key in table:raise ValueError('Duplicated native path')
                col=r['choice'] if r['choice']>=0 else k if r['tie'] else k+1
                table[key]=(np.eye(k+2)[col],r['label'])
            paths[gain]=table
        arrays={family:[] for family in ('moderate','wide')}
        saved=producer['tasks'][task]
        for key,rows in sorted(human.items()):
            labels={r['true_label_vision'] for r in rows}
            if len(labels)!=1:raise ValueError('Human source label changed')
            label=next(iter(labels));valid=[r for r in rows if r['valid_choice'] and r['choice_vision']>=0]
            if not valid:raise ValueError('Missing human response distribution; no imputation')
            h=np.bincount([r['choice_vision'] for r in valid],minlength=k+2)/len(valid)
            inner=saved['source_folds'][key[0]];reference=[]
            for repeat in range(3):
                p,actual=paths[1.][key+(repeat,)]
                if actual!=label:raise ValueError('Human/native category alignment differs')
                reference.append(p)
            ref=brier_parts(reference,h)
            for family in arrays:
                model=saved['folds'][inner]['families'][family]
                if model['status']!='converged':raise ValueError('No valid probability diagnostic for invalid fitted weights')
                weights=population_weights(family,model['lam']);z=[]
                for repeat in range(3):
                    z.append(sum(w*paths[g][key+(repeat,)][0] for g,w in weights.items()))
                score=brier_parts(z,h)
                arrays[family].append(dict(source_id=key[0],noise=key[1],label=label,inner=inner,
                    naive_candidate_minus_reference=score['naive']-ref['naive'],
                    off_diagonal_candidate_minus_reference=score['off_diagonal']-ref['off_diagonal'],
                    three_pair_differences=(np.asarray(score['per_repeat_pair'])-ref['per_repeat_pair']).tolist()))
        summaries={}
        for family,rows in arrays.items():
            summaries[family]=dict(images=len(rows),naive_Brier_difference=float(np.mean([r['naive_candidate_minus_reference'] for r in rows])),
                off_diagonal_Brier_difference=float(np.mean([r['off_diagonal_candidate_minus_reference'] for r in rows])),
                three_pair_differences=np.mean([r['three_pair_differences'] for r in rows],axis=0).tolist(),
                interpretation='Negative candidate-minus-reference is favorable; finite-path sensitivity only, not a new accepted fit or unbiased full-pipeline estimate.')
        results[task]=dict(summaries=summaries,per_image_diagnostic=arrays)
    result=dict(schema='post_review_population_MC_sensitivity_result_v30',status='diagnostic_complete_not_acceptance',
        registration=bind(REG),tasks=results,original_primary_decision_unchanged=True,
        new_human_fits=0,new_native_paths=0,held_original_outer_outcomes_read=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else audit(a.output) if a.output else p.error('--register or --output required')
    print(json.dumps(dict(status=r['status'])))
