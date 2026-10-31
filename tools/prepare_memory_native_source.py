"""Prepare a source-only K3 capsule and paired reference/new-memory plan.

No notebook is submitted, and no GPU budget is reserved. Publication of this
private source input is separate from notebook activation after the currently
running/queued scientific work is terminal and its costs are known.
"""
from pathlib import Path
import argparse,copy,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule
from behavioral.research.connector_plan import make_plan
from decision.extended import ExtendedCircuit
from tools.build_robust_wang_jobs import capsule_files
from tools.build_human_pilot import isolated_import_check


def candidates(new_case):
    return [dict(id=name,evidence_case=case,gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict(),
        proposal='Same-run reference anchor and visual-TRAIN-locked balanced causal memory')
        for name,case in [('coupling-0','reference-global-temporal'),('coupling-3',new_case)]]


def replace_evidence(original,files):
    """Change evidence payloads only; every executable/runtime byte is retained."""
    with zipfile.ZipFile(original) as z:
        source=json.loads(z.read('source_manifest.json'))
        retained={name:z.read(name) for name in z.namelist() if not name.startswith('evidence_inputs/') and name!='source_manifest.json'}
        if any(hashlib.sha256(value).hexdigest()!=source['files'][name] for name,value in retained.items()):raise ValueError('Original source payload changed')
    if any(not name.startswith('evidence_inputs/') for name in files):raise ValueError('A sensory replacement cannot change executable code')
    merged=dict(retained,**files);source=copy.deepcopy(source)
    source.update(files={name:hashlib.sha256(value).hexdigest() for name,value in sorted(merged.items())},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,contains_spike_derived_class_evidence=True)
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
        for name,value in sorted(dict(merged,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,value)
    return memory.getvalue(),source,retained


def prepare(source_jobs,source_state,bank,output,isolation):
    source_jobs,source_state,bank,output,isolation=(Path(p).resolve() for p in (source_jobs,source_state,bank,output,isolation))
    if output.exists() or isolation.exists():raise FileExistsError('Preserve source preparations and import checks')
    jobs,state=read(source_jobs),read(source_state);old=next(j for j in jobs['jobs'] if j['tasks']==['3class']);saved=state['jobs'][old['job']]
    inventory_path=source_state.parent/'artifact_inventory'/(old['job']+'.json');inventory=read(inventory_path);proof_path=source_state.parent/'verified_causal/comparison.json';proof=read(proof_path)
    entry=next(j for j in proof['jobs'] if j['task']=='3class')
    if (old['account']!='yshahir' or saved['ref']!=old['kernel_slug'] or saved['version_number']!=1 or saved['status']!='COMPLETE'
            or proof['status']!='verified' or entry['status']!='verified' or proof['jobs_manifest_sha256']!=sha(source_jobs)
            or not inventory['backup_complete'] or entry['inventory_sha256']!=sha(inventory_path) or sha(old['bundle_path'])!=old['bundle_sha256']):
        raise ValueError('Complete independently verified original K3 source required')
    prepared=read(bank/'preparation.json')
    if prepared['status']!='prepared_not_submitted' or prepared['manifest_sha256']!=sha(bank/'manifest.json') or prepared['test_used_for_selection'] or prepared['human_data_used']:
        raise ValueError('Locked, independently transformed balanced-memory sensory capsule required')
    capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),'3class',old['expected_checkpoint_sha256']['3class'])
    rows=candidates(prepared['new_case']);plan=make_plan(capsule,'3class',rows)
    previous=[b for b in old['native_plan']['batches'] if b['setting']['id']=='coupling-0']
    anchor=[b for b in plan['batches'] if b['setting']['id']=='coupling-0']
    if [b['items'] for b in previous]!=[b['items'] for b in anchor] or old['seed']!=plan['seed']:
        raise ValueError('Reference/source/noise/slot/random-stream anchor is not matched')
    raw,source,retained=replace_evidence(old['bundle_path'],capsule_files(bank,'3class'))
    output.mkdir(parents=True);bundle=output/'source_K3.zip';bundle.write_bytes(raw)
    isolated_import_check(raw,isolation,extra_modules=('bridge.evidence_capsule','behavioral.research.connector_gpu','behavioral.research.connector_plan','decision.extended_validation'))
    isolated_capsule=EvidenceCapsule(isolation/'evidence_inputs',sha(isolation/'evidence_inputs/manifest.json'),'3class',old['expected_checkpoint_sha256']['3class'])
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:raise ValueError('New source ZIP CRC failed')
        if any(z.read(name)!=value for name,value in retained.items()):raise ValueError('Executable or dependency payload changed')
    digest=sha(bundle);name='wang-3c-memory-source';job=dict(job=name,account=old['account'],profile=old['profile'],bundle_path=str(bundle),bundle_sha256=digest,
        bundle_input=dict(ref=old['account']+'/wang-source-3c-'+digest[:12],file_name='wang_source.bin',version=1,sha256=digest,is_private=True),
        submission_allowed=False,gpu_budget_reserved=False)
    write(output/'source_only_manifest.json',dict(schema='private_wang_source_only_v1',jobs=[job],notebook_submission_allowed=False))
    write(output/'native_plan.json',plan)
    result=dict(schema='balanced_memory_native_source_v1',status='prepared_source_only_not_submitted',code_sha256=sha(__file__),
        source_jobs=str(source_jobs),source_jobs_sha256=sha(source_jobs),source_state=str(source_state),source_native_proof=str(proof_path),source_native_proof_sha256=sha(proof_path),
        source_notebook_ref=old['kernel_slug'],source_version=1,source_bundle_sha256=old['bundle_sha256'],source_only_manifest=str(output/'source_only_manifest.json'),
        source_only_manifest_sha256=sha(output/'source_only_manifest.json'),new_bundle=str(bundle),new_bundle_sha256=digest,new_private_input=job['bundle_input'],
        evidence_manifest=str(bank/'manifest.json'),evidence_manifest_sha256=sha(bank/'manifest.json'),portable_manifest_sha256=sha(isolation/'evidence_inputs/manifest.json'),
        native_plan=str(output/'native_plan.json'),native_plan_sha256=sha(output/'native_plan.json'),planned_batches=len(plan['batches']),
        replicas=20,neurons_per_replica=2000,dt_ms=.1,method='Euler',precision='float64',original_recurrent_parameters_fixed=True,
        planned_new_noisy_native_paths=300,planned_new_control_paths=80,actual_new_neural_paths=0,planned_neural_repeats_per_image=1,global_gain=8.,window_ms=1000.,
        historical_models_retained=list(capsule.cases),reference_anchor_source_noise_slots_matched=True,
        historical_reuse_gate='Do not pool historical competitor paths until new reference input and sorted spike tuples exactly reproduce the old same-seed/slot anchor. Reused paths are not new repetitions.',
        source_code_changed=False,dependency_payloads_changed=False,isolated_imports_verified=True,isolated_case_count=len(isolated_capsule.cases),
        reserved_gpu_seconds=0,submission_allowed=False,budget_check_deferred=True,existing_phase_cap_seconds=14400,
        forecast_seconds=450+45*len(plan['batches'])+300,no_automatic_submission=True,no_automatic_retry=True,snn_training=False,human_data_uploaded=False,goal_complete=False)
    write(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source-jobs','source-state','bank','output','isolation'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.source_jobs,a.source_state,a.bank,a.output,a.isolation)
    print(json.dumps(dict(status=r['status'],planned_batches=r['planned_batches'],bundle_sha256=r['new_bundle_sha256'],submission_allowed=False,goal_complete=False)))
