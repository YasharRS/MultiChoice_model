"""Check all original choice guards, without substituting a lower joint score."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json

def check(source,output):
    source,output=Path(source).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every diagnostic')
    value=read(source)
    if value['held_rows_read'] or value['schema']!='independently_sealed_initial_behavioral_TRAIN_diagnostic_v29':raise ValueError('Independently sealed ownTRAIN component diagnostic required')
    comparisons=[];contexts=[]
    for task in ('3class','4class'):
        for context in (f'{g}_{i}' for g in ('source','subject') for i in range(5)):
            ref=next(r for r in value['rows'] if (r['family'],r['task'],r['context'],r['model'])==('full_Wang',task,context,'reference'))
            if ref['J'] is None:raise ValueError('Incomplete matched reference')
            feasible=[]
            for row in value['rows']:
                if (row['family'],row['task'],row['context'])!=('independent_counter',task,context):continue
                differences=None
                if row['J'] is not None:
                    differences={n:row['raw'][n]-ref['raw'][n] for n in ('choice_jsd','accuracy_mae')}
                    differences.update({n:row[n]-ref[n] for n in ('max_response_bias','tie_fraction','timeout_fraction')})
                passed=differences is not None and max(differences.values())<=1e-12
                if passed:feasible.append(row['model'])
                comparisons.append(dict(task=task,context=context,model=row['model'],report_status=row['status'],
                    valid_complete_objective=row['J'] is not None,all_choice_guards_passed=passed,differences_vs_reference=differences,
                    joint_improved=row['J']<ref['J'] if row['J'] is not None else None))
            contexts.append(dict(task=task,context=context,feasible_counter_points=feasible))
    result=dict(schema='same_support_counter_vs_Wang_initial_TRAIN_choice_guards_v29',source=dict(path=str(source),sha256=sha(source)),source_sha256=sha(__file__),
        comparisons=comparisons,contexts=contexts,feasible_contexts=sum(bool(c['feasible_counter_points']) for c in contexts),
        interpretation='Joint loss or even lower choiceJSD may coexist with worse accuracy-matching/bias. No model promoted. None of these overlapping TRAIN diagnostics establishes held superiority or necessity of Wang recurrence.',
        next_action='Keep actual native Wang BO and its existing separate guards. A future fair counter search needs registered feasibility restoration if no counter point satisfies all guards; never pretend the Wang reference is a counter parameter-space observation.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=0,new_native_paths=0,held_outcomes_used=False,GP_history_changed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=check(a.input,a.output);print(json.dumps(dict(feasible_counter_contexts=r['feasible_contexts'],checked=len(r['comparisons']),held_outcomes_used=False)))
