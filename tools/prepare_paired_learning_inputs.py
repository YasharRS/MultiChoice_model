"""Pin both audited learning arms for one future four-case feature extraction.

Metadata/tensor checks only: no new inference, GPU submission, training, human
observations or TEST nomination. The original pixel/feature reference stays
unchanged; the SG and class-STDP cases have distinct full identities.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory
from vision.frozen_case_cache import fingerprint
from vision.frozen_cases import restore_learned_case
from vision.balanced_retraining import diagnostic_key


def prepare(review_path,jobs,state,reference_inputs,output):
    review_path,jobs,state,reference_inputs,output=map(lambda p:Path(p).resolve(),
        (review_path,jobs,state,reference_inputs,output))
    if output.exists():raise FileExistsError('Preserve each paired feature-input audit')
    review,manifest,deploy,reference=map(read,(review_path,jobs,state,reference_inputs))
    if (review.get('schema')!='verified_paired_conv3_training_artifacts_v1'
            or review.get('status')!='verified_artifacts_and_physical_inference'
            or review['jobs_manifest_sha256']!=sha(jobs) or review['deployment_sha256']!=sha(state)
            or review['code_sha256']!=sha(ROOT/'tools/review_paired_sg_stdp.py')
            or review['human_fit_accepted'] is not False or review['completed_pairs']!=1794):
        raise ValueError('Unchanged completed paired learning artifact review required')
    if len(manifest['jobs'])!=1:raise ValueError('One exact learning source required')
    job=manifest['jobs'][0];saved=deploy['jobs'][job['job']]
    if (job['family']!='paired_sg_stdp' or job['tasks']!=['3class'] or saved['status']!='COMPLETE'
            or saved['version_number']!=1 or saved['ref']!=review['ref']
            or saved['ref']!=job['kernel_slug'] or job['test_selection'] is not False):
        raise ValueError('Paired learning source scope/version differs')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=review['inventory_sha256']:
        raise ValueError('Exact complete learning outputs changed')
    report=inv.json('research_outputs/learning/report.json');protocol=inv.json('research_outputs/learning/protocol.json')
    if (reference.get('schema')!='pinned_frozen_case_inputs_v1' or reference['status']!='prepared_no_inference'
            or reference['task']!='3class' or reference['human_data_included'] is not False
            or reference['test_used_to_select_weights'] is not False
            or reference['expected_initial_parameter_sha256']!=job['initial_identity']['parameter_sha256']
            or reference['expected_checkpoint_sha256']!=job['expected_checkpoint_sha256']['3class']
            or reference['model_settings']!=job['training_initial_model_settings']
            or sha(reference['test_proof'])!=reference['test_proof_sha256']
            or sha(reference['review'])!=reference['review_sha256']):
        raise ValueError('Original pixel/feature reference differs from the paired physical parent')
    classes=['cow','dog','horse'];source_values=sorted([r['source_id'],classes.index(r['source_id'].split('/')[0]),
        r['source_sha256'],r['mask_sha256']] for r in protocol['source_hashes'])
    if len(source_values)!=1122 or fingerprint(source_values)!=reference['train_sources_digest']:
        raise ValueError('TRAIN source/mask pixels differ from the established four-case comparison')
    cases={};baseline=diagnostic_key(report['baseline_diagnostic'])
    for arm,case_id in [('sg','sg'),('stdp','class_stdp')]:
        nomination=review['arms'][arm];prefix='research_outputs/learning/'+arm+'/best'
        weight,metadata=inv.get(prefix+'.net'),inv.get(prefix+'.json');meta=read(metadata)
        if (not nomination['trained'] or not nomination['conv3_changed']
                or tuple(nomination['noisy_diagnostic_key'])<=baseline
                or meta['epoch']!=nomination['epoch'] or meta['weight_sha256']!=nomination['checkpoint_sha256']):
            raise ValueError('No improved TRAIN-only nomination for '+arm)
        model,identity=restore_learned_case(weight,metadata,'3class',expected_metadata_sha256=sha(metadata))
        if identity['parameter_sha256']!=nomination['parameter_sha256'] or meta['channel_thresholds']!=job['fixed_channel_thresholds']:
            raise ValueError('Nominated SNN/physical activation changed')
        cases[case_id]=dict(ref=job['kernel_slug'],version=1,learning_arm=arm,family=meta['family'],
            canonical_weight_path=prefix+'.net',canonical_metadata_path=prefix+'.json',weight_sha256=sha(weight),
            metadata_sha256=sha(metadata),parameter_sha256=identity['parameter_sha256'],identity=identity,
            reported_TRAIN_nomination=nomination['noisy_diagnostic_key'],scores_independently_recomputed=False)
    result=dict(schema='pinned_paired_learning_cache_inputs_v1',status='prepared_no_inference',task='3class',classes=classes,
        cases=['original','physical_initial','sg','class_stdp'],trained_cases=cases,
        expected_checkpoint_sha256=reference['expected_checkpoint_sha256'],
        expected_initial_parameter_sha256=reference['expected_initial_parameter_sha256'],
        train_sources_digest=reference['train_sources_digest'],expected_train_sources=1122,expected_rows=7380,
        model_settings=job['training_initial_model_settings'],fixed_channel_thresholds=job['fixed_channel_thresholds'],
        reference_test=reference['reference_test'],preprocessing='gray_background',
        input_recipe='One shared canonical source/pixel path per image: TRAIN six cumulative-gray127 variants,seed42,JPEG95; original TEST files unchanged',
        shared_Conv1_2_required=True,temporal_bins=30,spatial_shape=[15,15],
        review=str(review_path),review_sha256=sha(review_path),source_jobs=str(jobs),source_jobs_sha256=sha(jobs),
        source_state=str(state),source_state_sha256=sha(state),source_inventory=str(inv.path),source_inventory_sha256=sha(inv.path),
        original_reference_inputs=str(reference_inputs),original_reference_inputs_sha256=sha(reference_inputs),
        original_TEST_proof=reference['test_proof'],original_TEST_proof_sha256=reference['test_proof_sha256'],
        human_data_included=False,test_used_to_select_weights=False,new_inference_performed=False,
        snn_training=False,human_fit_accepted=False,goal_complete=False,code_sha256=sha(__file__))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('review-path','jobs','state','reference-inputs','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.review_path,a.jobs,a.state,a.reference_inputs,a.output)
    print(json.dumps(dict(status=r['status'],cases=r['cases'],expected_rows=r['expected_rows'],new_inference_performed=False)))
