"""Original separate choice guards on actual full-Wang and true-OFF paths."""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.v30_native_behavior_inputs import inputs,comparisons,fit_cells,GUARDS,bind
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from tools.summarize_pooled_human_fit import learn_noimage,predict_noimage,metrics_for_prediction
from tools.kaggle_parallel_vision import write_json


def screen(registration,bank_root,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every actual ownTRAIN comparison')
    cpu,tick=time.process_time(),time.monotonic();reg,banks,cells,rows,contexts=inputs(registration,bank_root)
    values={};matrices={};humans={};noimage={};scopes={}
    for task,c in contexts.items():
        k=int(task[0]);target=make_target(c['train'],k,norms=c['fold']['norms'])
        humans[task]=target.matrix.tolist()
        mapping=learn_noimage(c['train'],k);prediction=predict_noimage(mapping,[g[0] for g in target.groups])
        noimage[task]=dict(status='descriptive_TRAIN_control_pending_independent_mean_review',training_mapping=mapping,
            raw=metrics_for_prediction(target,prediction),noise_only_not_class_or_image_predictor=True)
        scopes[task]=dict(context='source_0',human_rows=len(c['train']),people=20,images=len(c['ids']),sources=c['source_ids'],
            image_indices=c['ids'],pilot_TRAIN_signature=c['pilot_TRAIN_signature'],original_ownTRAIN_signature=c['fold']['train_signature'],
            original_human_human_margins=c['fold']['human_human_margins'])
        for name,cell in cells.items():
            if cell['task']!=task:continue
            values[name]=metrics(rows[name],k,target.matrix);matrices[name]=make_native(rows[name],k).matrix.tolist()
    cases=[]
    for pair in comparisons():
        left,right=pair['cell'],pair['reference_cell'];guards={g:values[left][g]<=values[right][g]+1e-12 for g in GUARDS}
        physical=bool(cells[left]['native_controls_eligible'] and cells[right]['native_controls_eligible'])
        cases.append(dict(pair,task=cells[left]['task'],choice_guards=guards,native_controls_eligible=physical,
            eligible_precision_candidate=pair['kind']=='precision_candidate' and physical and all(guards.values()),
            candidate_metrics=values[left],reference_metrics=values[right],joint_objective=None))
    qualified,needed=fit_cells(cases,cells)
    result=dict(schema='actual_sensory_precision_and_recurrence_ownTRAIN_choice_screen_v30',status='TRAIN_choice_screen_complete',
        registration=bind(registration),bank_root=str(Path(bank_root).resolve()),native_banks=banks,scopes=scopes,cells=cells,
        cases=cases,all_cells=values,response_matrices=matrices,human_response_matrices=humans,noimage_TRAIN_controls=noimage,
        qualified_precision_cells=qualified,needed_matched_reporter_cells=needed,observer_fits=0,held_human_outcomes_read=False,
        fixed_ablation_not_equal_optimization_superiority=True,best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','bank-root','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=screen(a.registration,a.bank_root,a.output);print(json.dumps(dict(status=r['status'],qualified=r['qualified_precision_cells'])))
