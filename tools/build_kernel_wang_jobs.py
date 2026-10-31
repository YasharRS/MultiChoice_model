"""Prepare a full-Wang linear/kernel comparison without changing neuronal code.

Only the new sensory reader/arrays and an already pinned offline wheelhouse are
added to an independently verified native source. Preparation never submits.
"""
from __future__ import annotations
import argparse,copy,hashlib,io,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.connector_plan import make_plan
from decision.extended import ExtendedCircuit
from bridge.kernel_capsule import KernelEvidenceCapsule
from tools.build_robust_wang_jobs import capsule_files
from tools.build_human_pilot import isolated_import_check
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_targeted_wang_stage import replace_job


BUDGET_ROUNDS=('20261031t185643z','20261031t195413z','20261031t195654z','20261031t201300z')
ACCOUNTS={'3class':('yasharrshahir','personal'),'4class':('yasharrs','yasharrs')}


def candidates():
    return [dict(id='coupling-'+str(i),evidence_case=name,gain=gain,contrast=1.,window_ms=1000.,
                 circuit=ExtendedCircuit().to_dict(),proposal='TRAIN-locked kernel family and prespecified global input gains; original full Wang fixed')
        for i,(name,gain) in enumerate([('reference-global-temporal',8.),('causal-kernel',8.),('causal-kernel',16.)])]


def extra_capsule_files(bank,task):
    files=capsule_files(bank,task);manifest=read(bank/'manifest.json')
    for case in manifest['tasks'][task]['cases'].values():
        if case['family']!='causal_cumulative_anchored_rff':continue
        for path_key,hash_key in (('training_review_relative_path','training_review_sha256'),
                                  ('original_training_metadata_relative_path','original_training_metadata_sha256')):
            relative=case[path_key];path=(bank/relative).resolve()
            if not path.is_relative_to(bank.resolve()) or sha(path)!=case[hash_key]:raise ValueError('Kernel proof escaped or changed')
            files['evidence_inputs/'+relative]=path.read_bytes()
    return files


def repack(original,offline,inputs,reader):
    with zipfile.ZipFile(original) as z:
        provenance=json.loads(z.read('source_manifest.json'))
        retained={name:z.read(name) for name in z.namelist() if name!='source_manifest.json' and not name.startswith('evidence_inputs/')}
        if any(hashlib.sha256(value).hexdigest()!=provenance['files'][name] for name,value in retained.items()):raise ValueError('Verified native source changed')
    with zipfile.ZipFile(offline) as z:
        pinned=json.loads(z.read('source_manifest.json'))
        wheels={name:z.read(name) for name in z.namelist() if name.startswith('wheelhouse/')}
        if not wheels or any(hashlib.sha256(value).hexdigest()!=pinned['files'][name] for name,value in wheels.items()):raise ValueError('Pinned offline wheels changed')
    if any(not name.startswith('evidence_inputs/') for name in inputs):raise ValueError('Sensory inputs may not replace executable code')
    shim=b'from .kernel_capsule import KernelEvidenceCapsule as EvidenceCapsule\n'
    files=dict(retained,**wheels,**inputs)
    files['bridge/evidence_capsule.py']=shim;files['bridge/kernel_capsule.py']=reader
    preserved={name:hashlib.sha256(value).hexdigest() for name,value in retained.items() if name!='bridge/evidence_capsule.py'}
    if any(files[name]!=retained[name] for name in preserved):raise ValueError('A neuronal/runtime byte changed')
    source=copy.deepcopy(provenance);source.update(files={name:hashlib.sha256(raw).hexdigest() for name,raw in sorted(files.items())},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,contains_spike_derived_class_evidence=True,
        kernel_revision='new_reader_only_neuronal_runtime_retained',retained_runtime_sha256=preserved)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
            item=zipfile.ZipInfo(name,(1980,1,1,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED;z.writestr(item,raw)
    return stream.getvalue(),source


def scoped_costs(account):
    attempts=[]
    for rid in BUDGET_ROUNDS:
        _,items=previous_costs(rid,account);attempts.extend(dict(item,budget_round=rid) for item in items)
    identities=[(item['ref'],item['version']) for item in attempts]
    if len(identities)!=len(set(identities)):raise ValueError('Same submitted attempt counted twice')
    return sum(item['wall_seconds'] for item in attempts),attempts


def build(round_id,bank,source_jobs,source_state,source_proof,offline_jobs,part='kernel-c1'):
    bank,source_jobs,source_state,source_proof,offline_jobs=map(Path,(bank,source_jobs,source_state,source_proof,offline_jobs))
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Safe immutable part required')
    original=read(source_jobs);state=read(source_state);proof=read(source_proof);offline=read(offline_jobs)['jobs'][0]
    if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(source_jobs):raise ValueError('Independently verified original native source required')
    if sha(offline['bundle_path'])!=offline['bundle_sha256'] or not offline.get('offline_environment'):raise ValueError('Exact pinned offline source required')
    bank_manifest=read(bank/'manifest.json');prepared_bank=read(bank/'preparation.json')
    if prepared_bank['status']!='prepared_not_submitted' or prepared_bank['manifest_sha256']!=sha(bank/'manifest.json') or prepared_bank['test_used_for_selection'] or prepared_bank['human_data_used']:
        raise ValueError('TRAIN-locked independently reconstructed kernel inputs required')
    run_id=round_id+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if prepared.exists() or work.exists():raise FileExistsError('Inspect every existing preparation; never recreate')
    roles=[]
    for task,(account,profile) in ACCOUNTS.items():
        old=next(j for j in original['jobs'] if j['tasks']==[task]);saved=state['jobs'][old['job']]
        inv_path=source_state.parent/'artifact_inventory'/(old['job']+'.json');inv=read(inv_path)
        if saved['status']!='COMPLETE' or saved['version_number']!=1 or not inv['backup_complete'] or inv['ref']!=old['kernel_slug'] or sha(old['bundle_path'])!=old['bundle_sha256']:
            raise ValueError('Complete preserved exact-v1 native source required')
        if old['packages']!=offline['packages']:raise ValueError('Native package pins differ')
        used,history=scoped_costs(account);budget=min(3600,int(14400-used))
        capsule=KernelEvidenceCapsule(bank,sha(bank/'manifest.json'),task,old['expected_checkpoint_sha256'][task]);rows=candidates();plan=make_plan(capsule,task,rows)
        forecast=450+32*len(plan['batches'])+300
        if budget<forecast:raise ValueError('Existing shared round cap cannot cover full comparison and saves')
        roles.append((task,account,profile,old,used,history,budget,capsule,plan,forecast))
    prepared.mkdir(parents=True);work.mkdir(parents=True);jobs=[];sources={};checks=[]
    for task,account,profile,old,used,history,budget,capsule,plan,forecast in roles:
        k=int(task[0]);raw,source=repack(old['bundle_path'],offline['bundle_path'],extra_capsule_files(bank,task),(ROOT/'bridge/kernel_capsule.py').read_bytes())
        bundle=prepared/f'source_K{k}.zip';bundle.write_bytes(raw);sources[str(k)]=source
        isolated=ROOT.parent/'work'/('ki'+str(k)+'_'+hashlib.sha256(run_id.encode()).hexdigest()[:8])
        isolated_import_check(raw,isolated,extra_modules=('bridge.kernel_capsule','bridge.evidence_capsule','behavioral.research.connector_gpu','decision.extended_validation'))
        portable=read(isolated/'evidence_inputs/manifest.json')
        transported=KernelEvidenceCapsule(isolated/'evidence_inputs',sha(isolated/'evidence_inputs/manifest.json'),task,old['expected_checkpoint_sha256'][task])
        import numpy as np
        for name in capsule.cases:
            for split in ('test_clean','test_noisy'):np.testing.assert_array_equal(capsule.arrays[name][split],transported.arrays[name][split])
        name=f'wang-{k}c-{part}';folder=prepared/name;folder.mkdir();slug=account+'/'+name+'-'+round_id
        job=copy.deepcopy(old);job.pop('notebook_sha256',None)
        private=dict(ref=account+'/wang-source-'+str(k)+'c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
        job.update(job=name,account=account,profile=profile,round_id=round_id,run_id=run_id,stage='research_kernel_wang',
            directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,native_plan=plan,
            bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),bundle_input=private,
            expected_input_versions={private['ref'].split('/')[1]:dict(owner=account,version=1)},
            evidence_capsule=dict(relative_directory='evidence_inputs',manifest_sha256=sha(isolated/'evidence_inputs/manifest.json')),
            evidence_origin_manifest=str((bank/'manifest.json').resolve()),evidence_origin_manifest_sha256=sha(bank/'manifest.json'),
            offline_environment=offline['offline_environment'],wall_seconds=budget,round_account_budget_seconds=14400,
            prior_gpu_wall_seconds=used,prior_gpu_attempts=history,budget_related_rounds=list(BUDGET_ROUNDS),
            requested_machine_shape='NvidiaTeslaP100',gpu_required=True,stimulus_envelope_ms=1050,
            family='TRAIN-locked causal kernel versus linear evidence; full original2000-neuron Wang',
            recurrent_fitting=False,joint_search=False,controlled_coupling=True,controlled_coupling_design='kernel_train_v1',
            kernel_comparison=True,new_unique_intrinsic_parameter_points=0,snn_training=False,human_data_uploaded=False,
            joint_reference=dict(candidates()[0],mapping_sha256=capsule.cases['reference-global-temporal']['mapping_sha256']),
            scientific_preflight=dict(eligible=True,training_kernel_independently_verified=True),
            no_automatic_retry=True,no_automatic_next_stage=True,new_round_reason='New TRAIN-locked nonlinear connector; all current learning-round costs retained')
        meta=read(Path(old['directory'])/'kernel-metadata.json');notebook=nbformat.read(Path(old['directory'])/meta['code_file'],as_version=4)
        cells=[cell for cell in notebook.cells if cell.cell_type=='code'];cells[0].source=replace_job(cells[0].source,job)
        for cell in cells:
            if 'WANG_STAGE installing_dependencies' in cell.source:cell.source=offline_execute(cell.source)
            cell.outputs=[];cell.execution_count=None
        notebook.cells[0].source='# Full Wang: frozen linear versus causal-kernel evidence\n20 independent2000-neuron circuits, dt0.1ms, float64. Original recurrent dynamics. No SNN retraining or human data. TRAIN-only connector selection; prespecified gains8/16. Human fitting is local and subsequent.'
        path=folder/'wang_robust.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
        meta.update(id=slug,title=slug.split('/')[1],code_file=path.name,is_private=True,enable_gpu=True,machine_shape='NvidiaTeslaP100',dataset_sources=[private['ref']],kernel_sources=[])
        write(folder/'kernel-metadata.json',meta);write(folder/'job-spec.json',job);jobs.append(job)
        checks.append(dict(task=task,source_ref=old['kernel_slug'],source_bundle_sha256=old['bundle_sha256'],new_bundle_sha256=sha(bundle),
            preserved_runtime_files=len(source['retained_runtime_sha256']),neuronal_code_unchanged=True,
            isolated_imports_passed=True,transported_arrays_exact=True,plan_batches=len(plan['batches']),
            wall_cap_seconds=budget,prior_scope_seconds=used,forecast_seconds=forecast))
    result=dict(original,run_id=run_id,round_id=round_id,stage='research_kernel_wang',jobs=jobs,source_manifests=sources)
    write(prepared/'jobs_manifest.json',result);write(work/'preparation.json',dict(status='prepared_not_submitted',checks=checks,
        raw_human_upload=False,existing_round_cap_not_reset=True,source_proof_sha256=sha(source_proof)))
    return dict(jobs=str((prepared/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()),checks=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--part',default='kernel-c1')
    for key in ('bank','source-jobs','source-state','source-proof','offline-jobs'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.round_id,a.bank,a.source_jobs,a.source_state,a.source_proof,a.offline_jobs,a.part)))
