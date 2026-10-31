"""Pin a nominated learned SNN and the original pixel/feature references.

No new inference, human observations or TEST-based model selection. The result
is portable metadata for an original/physical-initial/trained cache experiment.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact
from bridge.activation_data import load_activation_test
from vision.frozen_case_cache import fingerprint
from vision.frozen_cases import restore_learned_case
from vision.config import get_task


def prepare(review_path,test_proof,task,output):
    review_path,test_proof,output=map(Path,(review_path,test_proof,output))
    if output.exists():raise FileExistsError('Preserve every fixed-weight input audit')
    review=read(review_path);proof=read(test_proof);spec=get_task(task)
    matches=[r for r in review['cases'] if r['task']==task and r['status']=='weight_sources_verified'
             and r['variant']=='multiwinner_class_modulated']
    if len(matches)!=1:raise ValueError('One independently verified multiwinner weight nomination required')
    case=matches[0];inventory=read(case['inventory'])
    if sha(case['inventory'])!=case['inventory_sha256'] or not inventory['backup_complete']:
        raise ValueError('Learned checkpoint publication changed or remains incomplete')
    selected=next(r for r in case['snapshots'] if r['worker_selected'])
    if not selected['trained'] or case['selected_diagnostic']['score']<=case['initial_diagnostic']['score']:
        raise ValueError('No improved visual TRAIN nomination; do not spend a new GPU job unchanged')
    weight=artifact(inventory,'research_outputs/learning/best.net')
    metadata=artifact(inventory,'research_outputs/learning/best.json')
    source_rows=artifact(inventory,'research_outputs/learning/consumed_sources.json')
    expected_meta=next(r['sha256'] for r in inventory['files'] if r['name']=='research_outputs/learning/best.json')
    model,identity=restore_learned_case(weight,metadata,task,expected_metadata_sha256=expected_meta)
    meta=read(metadata);sources=read(source_rows)
    source_values=sorted([source,int(spec.classes.index(source.split('/',1)[0])),r['source_sha256'],r['mask_sha256']]
                         for source,r in sources.items())
    if len(source_values)!=spec.expected_counts['train_clean']:
        raise ValueError('Full canonical TRAIN image/mask provenance required')
    entry=proof['tasks'][task]
    if (proof['status']!='verified' or entry['classes']!=list(spec.classes)
            or entry['profile']!='gray_background' or entry['activation_settings']!={'conv1_t':5,'conv2_t':5}
            or entry['threshold']!=meta['model_settings']['conv3_t']):
        raise ValueError('Original TEST activation reference is not the matched scalar control')
    run='20261030t123102z-activation-test'
    original_inventory=ROOT.parent/'work/kaggle_parallel_vision'/run/'artifact_inventory/frozen-activation-test.json'
    if sha(original_inventory)!=proof['inventory_sha256']:
        raise ValueError('Original image/feature provenance inventory changed')
    original_report=read(artifact(original_inventory,'research_outputs/test_activation/'+task+'/cache_manifest.json'))
    reference={}
    for split in ('test_clean','test_noisy'):
        global_data=load_activation_test(test_proof,task,split,'global_sum')
        regional_data=load_activation_test(test_proof,task,split,'regional_sum')
        if global_data['samples']!=regional_data['samples']:raise ValueError('Original global/regional rows differ')
        rows=global_data['samples'];expected=original_report['splits'][split]
        if len(rows)!=len(expected['image_sha256']):raise ValueError('Original image SHA coverage differs')
        # Canonical output dtypes match event_summaries, independent of how an
        # earlier NPZ happened to store equivalent integer values.
        g=global_data['arrays']['global_sum'].astype(np.uint16)
        r=regional_data['arrays']['regional_sum'].astype(np.uint8)
        if not np.array_equal(g,r.sum(axis=(-2,-1))):raise ValueError('Original regional/global sums differ')
        import hashlib
        feature_hashes=[{name:hashlib.sha256(np.ascontiguousarray(a[i]).tobytes()).hexdigest()
                         for name,a in [('global_sum',g),('regional_sum',r)]} for i in range(len(rows))]
        from vision.threshold_sweep import sample_identity
        reference[split]=dict(n=len(rows),sample_order_sha256=sample_identity(rows),
                              image_sha256=expected['image_sha256'],feature_sha256=feature_hashes)
    result=dict(schema='pinned_frozen_case_inputs_v1',status='prepared_no_inference',task=task,classes=list(spec.classes),
        trained_case=dict(ref=case['ref'],version=1,weight_sha256=sha(weight),metadata_sha256=expected_meta,
                          parameter_sha256=identity['parameter_sha256'],channel_threshold_sha256=identity['channel_threshold_sha256']),
        expected_checkpoint_sha256=entry['checkpoint_sha256'],expected_initial_parameter_sha256=entry['parameter_sha256'],
        train_sources_digest=fingerprint(source_values),expected_train_sources=len(source_values),reference_test=reference,
        expected_rows=len(source_values)*6+sum(r['n'] for r in reference.values()),
        input_scope='TRAIN generated from canonical PNG/mask with epoch0seed42,JPEG95; original human TEST files unchanged',
        cases=['original','physical_initial','trained'],preprocessing='gray_background',model_settings=meta['model_settings'],
        review=str(review_path.resolve()),review_sha256=sha(review_path),test_proof=str(test_proof.resolve()),test_proof_sha256=sha(test_proof),
        inventory_sha256=case['inventory_sha256'],generator_recipe_changed_from_older_KERNEL_TRAIN=True,
        comparison_scope='All three cases see identical pixels; older TRAIN kernel scores are not a controlled weight-effect comparator',
        human_data_included=False,test_used_to_select_weights=False,human_fit_accepted=False,
        original_97_percent_control=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('review','test-proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True)
    a=p.parse_args();r=prepare(a.review,a.test_proof,a.task,a.output)
    print(json.dumps({k:r[k] for k in ('status','task','expected_rows','cases')}))
