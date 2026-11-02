"""Localize existing independently verified TRAIN gate failures, without fitting."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json


def audit(review_path,output):
    review_path,output=Path(review_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep the original tradeoff audit')
    r=read(review_path)
    if r['status']!='verified' or r['held_evaluation_performed'] or r['own_context_held_outcomes_used']:
        raise ValueError('Independent ownTRAIN-only review required')
    rows=[];invalid=[]
    for c in r['tasks']['4class']['contexts']:
        if not c['name'].startswith('source_'):continue
        if c['status']!='verified':
            invalid.append(dict(name=c['name'],status=c['status'],scored=False));continue
        a,b=c['inner_diagnostic'],c['visual_inner_diagnostic']
        rows.append(dict(context=c['name'],distribution_JSD=a['choice_jsd'],reference_distribution_JSD=b['choice_jsd'],
            distribution_improvement_fraction=1-a['choice_jsd']/b['choice_jsd'],
            pooled_accuracy_matching_MAE=a['accuracy_mae'],reference_pooled_accuracy_matching_MAE=b['accuracy_mae'],
            pooled_accuracy_error_regression_fraction=a['accuracy_mae']/b['accuracy_mae']-1,
            diagnostic_argmax_balanced_accuracy=a['argmax_balanced_accuracy'],recall=a['recall'],
            above_chance=a['argmax_balanced_accuracy']>.25,all_class_recalls_positive=min(a['recall'])>0,
            native_probability_domain_valid=c['maximum_step_probability']<=1,
            ownTRAIN_gate_qualified=c['ownTRAIN_gate_qualified']))
    if len(rows)!=4 or len(invalid)!=1:raise ValueError('Exact reviewed partial source-context coverage changed')
    tradeoff=all(x['distribution_improvement_fraction']>0 and x['pooled_accuracy_error_regression_fraction']>0 for x in rows)
    result=dict(schema='human_bridge_verified_TRAIN_gate_tradeoff_v1',status='verified',task='4class',
        independent_review=dict(path=str(review_path),sha256=sha(review_path)),valid_source_contexts=rows,
        invalid_source_contexts=invalid,all_valid_sources_show_JSD_accuracy_tradeoff=tradeoff,
        failed_native_gate_not_due_to_absent_class_recall_or_invalid_Poisson_rate=all(x['above_chance'] and x['all_class_recalls_positive'] and x['native_probability_domain_valid'] for x in rows),
        accuracy_interpretation='MAE of model diagnostic true-class probability against human correct-response frequency,not image-classification accuracy alone.',
        finding='Response distributions improve but pooled accuracy calibration worsens in every valid source context; numerical acceptance alone does not solve the scientific gate.',
        next_question='One registered TRAIN-only objective-alignment control could test pooled choice/accuracy tradeoff before changing vision or launching a new GPU grid.',
        absence_of_SNN_information_proved=False,new_fits=False,held_outcomes_read=False,new_neural_paths=0,
        human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__))
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.review,a.output);print(json.dumps(dict(status=r['status'],valid_sources=len(r['valid_source_contexts']),tradeoff=r['all_valid_sources_show_JSD_accuracy_tradeoff'])))
