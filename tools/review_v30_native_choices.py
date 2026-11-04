"""Independent scalar response metrics; no observer or held evaluation."""
from pathlib import Path
import argparse
import csv
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.v30_native_behavior_inputs import inputs,comparisons,fit_cells,bound,GUARDS,read,bind
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.kaggle_parallel_vision import write_json
from behavioral.research.pooled_protocol import training_signature


def review(producer,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each scalar independent review')
    cpu,tick=time.process_time(),time.monotonic();report=read(producer)
    reg,banks,cells,rows,contexts=inputs(report['registration']['path'],report['bank_root'])
    if banks!=report['native_banks'] or cells!=report['cells'] or bind(report['registration']['path'])!=report['registration']:
        raise ValueError('Producer native/registration provenance changed')
    protocol=bound(reg['protocol']);computed={};scopes={}
    for task,c in contexts.items():
        k=int(task[0]);sources=set(c['source_ids']);independent=[]
        with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                if row['task']!=task or row['source_id'] not in sources:continue
                for n in ('noise_level','decision_time_s','reaction_time_s','confidence_0_100'):
                    row[n]=float(row[n]) if row[n] else float('nan')
                for n in ('true_label_vision','choice_vision'):row[n]=int(row[n]) if row[n] else -1
                for n in ('valid_choice','valid_DT','valid_RT','valid_C'):
                    if row[n] not in ('True','False'):raise ValueError('Original masks required')
                    row[n]=row[n]=='True'
                independent.append(row)
        if training_signature(independent)!=c['pilot_TRAIN_signature'] or len(independent)!=len(c['train']):
            raise ValueError('Independent original ownTRAIN source membership differs')
        human=response_counts(independent,True,k)
        for name,cell in cells.items():
            if cell['task']!=task:continue
            computed[name]=scalar_metrics(human,response_counts(rows[name],False,k),k)
            if any(abs(v-report['all_cells'][name][n])>1e-12 for n,v in computed[name].items()):
                raise ValueError('Independent scalar response/noise/category weighting differs')
        scopes[task]=dict(human_rows=len(independent),pilot_TRAIN_signature=c['pilot_TRAIN_signature'])
    checked=[]
    for pair,saved in zip(comparisons(),report['cases']):
        if any(saved[n]!=v for n,v in pair.items()):raise ValueError('Prespecified scientific comparison omitted or reordered')
        left,right=pair['cell'],pair['reference_cell'];guards={g:computed[left][g]<=computed[right][g]+1e-12 for g in GUARDS}
        physical=bool(cells[left]['native_controls_eligible'] and cells[right]['native_controls_eligible'])
        passed=pair['kind']=='precision_candidate' and physical and all(guards.values())
        if guards!=saved['choice_guards'] or physical!=saved['native_controls_eligible'] or passed!=saved['eligible_precision_candidate']:
            raise ValueError('Original control or choice guards were relaxed')
        checked.append(dict(pair,choice_guards=guards,native_controls_eligible=physical,eligible_precision_candidate=passed))
    if len(report['cases'])!=8:raise ValueError('Every registered scientific comparison must remain')
    qualified,needed=fit_cells(checked,cells)
    if qualified!=report['qualified_precision_cells'] or needed!=report['needed_matched_reporter_cells']:
        raise ValueError('Candidate promotion and fair descriptive-control reporting must remain distinct')
    result=dict(schema='independent_actual_precision_recurrence_ownTRAIN_choice_review_v30',status='verified',producer=bind(producer),
        registration=report['registration'],native_banks=banks,cases=checked,all_cells=computed,scopes=scopes,
        qualified_precision_cells=qualified,needed_matched_reporter_cells=needed,independent_scalar_subject_source_balancing=True,
        held_human_outcomes_read=False,new_observer_fits=0,best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.producer,a.output);print(__import__('json').dumps(dict(status=r['status'],qualified=r['qualified_precision_cells'])))
