"""Independent scalar, subject/source-balanced replay of every choice gate."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.screen_nmda_full_TRAIN_choices import inputs,bound,GUARDS,COMPARISONS
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.nmda_train_confirmation_api import read,bind
from tools.kaggle_parallel_vision import write_json


def review(report,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent scalar replay')
    cpu,tick=time.process_time(),time.monotonic();producer=read(report)
    reg,bank,cells,rows,contexts=inputs(producer['registration']['path'],producer['native_bank']['path'])
    if producer['registration']!=bind(producer['registration']['path']) or producer['native_bank']!=bind(producer['native_bank']['path']):raise ValueError('Producer input bindings changed')
    computed={}
    for name,cell in cells.items():
        task=cell['task'];k=int(task[0]);human=response_counts(contexts[task]['train'],True,k)
        native=response_counts(rows[name],False,k);computed[name]=scalar_metrics(human,native,k)
        if any(abs(v-producer['all_cells'][name][n])>1e-12 for n,v in computed[name].items()):raise ValueError('Independent scalar/vector response discrepancy')
    if len(producer['cases'])!=len(COMPARISONS):raise ValueError('Every prospective scientific outcome must remain')
    checked=[]
    for name,reference in COMPARISONS:
        c=next(c for c in producer['cases'] if c['cell']==name and c['reference_cell']==reference)
        context=contexts[cells[name]['task']]
        guards={g:computed[name][g]<=computed[reference][g]+1e-12 for g in GUARDS}
        eligible=bool(cells[name]['entry']['readout_eligible'] and cells[reference]['entry']['readout_eligible'])
        passed=eligible and all(guards.values())
        if (guards!=c['choice_guards'] or eligible!=c['native_controls_eligible']
                or passed!=c['eligible_for_matched_TRAIN_observer_calibration']
                or c['candidate_endpoint']!=cells[name]['endpoint'] or c['reference_endpoint']!=cells[reference]['endpoint']
                or c['pilot_TRAIN_signature']!=context['pilot_TRAIN_signature']
                or c['original_ownTRAIN_signature']!=context['fold']['train_signature']
                or c['original_human_human_margins']!=context['fold']['human_human_margins']):raise ValueError('Original scope/guards/margins changed')
        checked.append(dict(cell=name,reference_cell=reference,choice_guards=guards,native_controls_eligible=eligible,
            eligible_for_matched_TRAIN_observer_calibration=passed,independent_metrics=dict(candidate=computed[name],reference=computed[reference])))
    result=dict(schema='independent_full_NMDA_ownTRAIN_choice_verification_v29',status='verified',producer_report=bind(report),registration=producer['registration'],
        checked=checked,all_cells=computed,qualified=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in checked),
        independent_scalar_subject_source_balancing=True,held_human_outcomes_read=False,observer_fits=0,
        best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(__import__('json').dumps(dict(status=r['status'],qualified=r['qualified'])))
