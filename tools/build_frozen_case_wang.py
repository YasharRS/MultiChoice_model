"""Prepare one matched SNN-case/full-Wang screen; never upload or submit.

Each case uses the same outcome-independent source/slot plan and five physical
settings. The native solver, 2000 neurons, CPU fixtures and offline wheels are
byte-preserved from an independently verified completed Wang producer.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.connector_plan import make_plan
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.extended import ExtendedCircuit
from tools.build_human_pilot import isolated_import_check
from tools.build_kernel_wang_jobs import BUDGET_ROUNDS,scoped_costs
from tools.build_kernel_wang_sampling import qualified_account
from tools.prepare_targeted_wang_stage import replace_job


ACCOUNTS=('yasharrs','yasharrshahir','yshahir','aahm18766','ibrainbytes')


def candidates():
    # Prespecified one-factor controls, identical across the six SNN cases.
    settings=[('baseline',8.,1000.,1.6,1.),('gain',16.,1000.,1.6,1.),
              ('duration',8.,500.,1.6,1.),('recurrence',8.,1000.,1.4,1.),
              ('inhibition',8.,1000.,1.6,1.2)]
    return [dict(id='case-'+name,evidence_case='causal-kernel',gain=gain,
                 contrast=1.,window_ms=window,
                 circuit=ExtendedCircuit(w_plus=wp,inhibition_scale=inh).to_dict(),
                 proposal='Prespecified matched SNN-case input/circuit control; no human or TEST outcome selection')
            for name,gain,window,wp,inh in settings]


def sensory_files(bank):
    bank=Path(bank).resolve();m=read(bank/'manifest.json')
    capsule=FrozenCaseEvidenceCapsule(bank,sha(bank/'manifest.json'),m['task'],m['identity']['checkpoint_sha256'])
    entry=capsule.cases['causal-kernel']
    specs={'visual_train_selection.json':m['selection_sha256'],
           'mapping.npz':entry['mapping_sha256'],'mapping.json':entry['mapping_metadata_sha256'],
           'training_review.json':entry['training_review_sha256']}
    specs.update({v['relative_path']:v['sha256'] for v in entry['splits'].values()})
    result={'evidence_inputs/manifest.json':(bank/'manifest.json').read_bytes()}
    for name,digest in specs.items():result['evidence_inputs/'+name]=capsule.bound(name,digest).read_bytes()
    return capsule,result


def repack(base,inputs,reader):
    with zipfile.ZipFile(base) as z:
        old=json.loads(z.read('source_manifest.json'))
        if set(z.namelist())!=set(old['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried base bytes')
        if any(hashlib.sha256(z.read(n)).hexdigest()!=d for n,d in old['files'].items()):raise ValueError('Base source changed')
        retained={n:z.read(n) for n in old['files'] if not n.startswith('evidence_inputs/')}
    if not inputs or any(not n.startswith('evidence_inputs/') or '..' in Path(n).parts for n in inputs):
        raise ValueError('Only safe sensory inputs may be supplied')
    preserved={n:hashlib.sha256(b).hexdigest() for n,b in retained.items() if n!='bridge/evidence_capsule.py'}
    protected={n:d for n,d in preserved.items() if n.startswith(('decision/','validation_evidence/'))}
    if not protected:raise ValueError('Verified neuronal source and fixtures required')
    files=dict(retained,**inputs)
    files['bridge/evidence_capsule.py']=b'from .frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule\n'
    files['bridge/frozen_case_capsule.py']=reader
    if any(hashlib.sha256(files[n]).hexdigest()!=d for n,d in preserved.items()):raise ValueError('Native runtime changed')
    manifest=dict(old,files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        contains_snn_conv_weights=False,contains_connector_weights=True,contains_spike_derived_class_evidence=True,
        kernel_revision='matched_frozen_SNN_case_reader_only_native_solver_unchanged',
        retained_runtime_sha256=preserved,retained_neuronal_sha256=protected)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in sorted(dict(files,**{'source_manifest.json':json.dumps(manifest,sort_keys=True).encode()}).items()):
            item=zipfile.ZipInfo(name,(1980,1,1,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED;z.writestr(item,raw)
    return stream.getvalue(),manifest


def build(bank,account,part,qualification_proof):
    bank=Path(bank).resolve();m=read(bank/'manifest.json');task=m['task'];case=m['case'];k=int(task[0])
    if account not in ACCOUNTS or not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):
        raise ValueError('Explicit authorized account and safe immutable stage required')
    phase='20261031t201300z';run_id=phase+'-'+part
    jobs_path=ROOT/'dist/kaggle_parallel_vision'/phase.replace(phase,phase+'-kernel-c1')/'jobs_manifest.json'
    previous=read(jobs_path);proof_path=ROOT.parent/'work/kaggle_parallel_vision'/(phase+'-kernel-c1')/'verified_03/comparison.json'
    proof=read(proof_path)
    if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(jobs_path):raise ValueError('Verified completed native source required')
    old=next(j for j in previous['jobs'] if j['tasks']==[task])
    if sha(old['bundle_path'])!=old['bundle_sha256']:raise ValueError('Native source ZIP changed')
    capsule,inputs=sensory_files(bank);qualification=qualified_account(account,phase,qualification_proof)
    used,attempts=scoped_costs(account);budget=min(3600,int(14400-used))
    plan=make_plan(capsule,task,candidates());forecast=450+40*len(plan['batches'])+300
    if budget<forecast:raise ValueError('Retained account budget cannot cover complete screen and saves')
    target=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if target.exists() or work.exists():raise FileExistsError('Inspect existing preparation; never overwrite')
    target.mkdir(parents=True);work.mkdir(parents=True)
    raw,source=repack(old['bundle_path'],inputs,(ROOT/'bridge/frozen_case_capsule.py').read_bytes())
    bundle=target/f'source_K{k}.zip';bundle.write_bytes(raw)
    isolated=ROOT.parent/'work'/('fcw'+str(k)+'_'+hashlib.sha256(run_id.encode()).hexdigest()[:8])
    isolated_import_check(raw,isolated,extra_modules=('bridge.frozen_case_capsule','bridge.evidence_capsule','behavioral.research.connector_gpu','decision.extended_validation'))
    transported=FrozenCaseEvidenceCapsule(isolated/'evidence_inputs',sha(isolated/'evidence_inputs/manifest.json'),task,m['identity']['checkpoint_sha256'])
    for split in ('test_clean','test_noisy'):np.testing.assert_array_equal(capsule.arrays['causal-kernel'][split],transported.arrays['causal-kernel'][split])
    name=f'wang-case-{k}c-'+case.replace('_','-');folder=target/name;folder.mkdir();slug=account+'/'+name+'-'+part
    private=dict(ref=account+'/wang-source-'+str(k)+'c-'+sha(bundle)[:12],file_name='wang_source.bin',version=1,sha256=sha(bundle),is_private=True)
    job=copy.deepcopy(old)
    for key in ('notebook_sha256','joint_reference','reference_scope','proposal_sha256','search_bounds','parameter_order','intrinsic_comparison_sha256','bundle_assembly','native_execution'):
        job.pop(key,None)
    job.update(job=name,account=account,profile='personal' if account=='yasharrshahir' else account,
        directory=str(folder.resolve()),kernel_slug=slug,run_id=run_id,round_id=phase,
        stage='research_frozen_case_wang',comparison_stage=plan['stage'],pilot_stage=plan['stage'],
        operation='matched_frozen_SNN_case_input_circuit_screen',family='Matched frozen SNN '+case+' / actual full Wang input and recurrence controls',
        profiles=[m['identity']['profile']],sensory_family='matched_frozen_SNN_case',
        expected_checkpoint_sha256={task:m['identity']['checkpoint_sha256']},snn_case=case,snn_case_identity=m['identity'],
        evidence_capsule=dict(relative_directory='evidence_inputs',manifest_sha256=sha(bank/'manifest.json')),
        evidence_origin_manifest=str(bank/'manifest.json'),evidence_origin_manifest_sha256=sha(bank/'manifest.json'),
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),bundle_input=private,
        expected_input_versions={private['ref'].split('/')[1]:dict(owner=account,version=1)},
        native_plan=plan,wall_seconds=budget,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        budget_related_rounds=list(BUDGET_ROUNDS),round_account_budget_seconds=14400,
        comparison_forecast_seconds=forecast,requested_machine_shape='NvidiaTeslaT4',gpu_required=True,
        stimulus_envelope_ms=1050,qualification=qualification,recurrent_fitting=True,
        varied_intrinsic_dimensions=['w_plus','inhibition_scale'],varied_sensory_dimensions=['gain','window_ms'],
        new_unique_intrinsic_parameter_points=3,frozen_case_comparison=True,kernel_comparison=False,
        controlled_coupling=False,joint_search=False,input_search=True,snn_training=False,
        human_data_uploaded=False,human_fitting=False,no_automatic_retry=True,no_automatic_next_stage=True,
        scientific_preflight=dict(eligible=True,case_mapping_independently_reviewed=True),
        new_round_reason='Controlled new SNN/threshold comparison with input and intrinsic Wang controls; existing phase cap retained')
    metadata=read(Path(old['directory'])/'kernel-metadata.json')
    notebook=nbformat.read(Path(old['directory'])/metadata['code_file'],as_version=4)
    cells=[c for c in notebook.cells if c.cell_type=='code'];cells[0].source=replace_job(cells[0].source,job)
    for cell in cells:cell.outputs=[];cell.execution_count=None
    notebook.cells[0].source='# Matched frozen SNN case → full Wang\nSame source/slot streams across cases; five prespecified input/recurrence controls. Twenty independent 2000-neuron circuits, dt 0.1 ms, Euler float64. Human fitting is local and subsequent; no raw human data.'
    path=folder/'wang_case.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    metadata.update(id=slug,title=slug.split('/')[1],code_file=path.name,is_private=True,enable_gpu=True,machine_shape='NvidiaTeslaT4',dataset_sources=[private['ref']],kernel_sources=[])
    write(folder/'kernel-metadata.json',metadata);write(folder/'job-spec.json',job)
    manifest=dict(previous,run_id=run_id,round_id=phase,stage='research_frozen_case_wang',jobs=[job],source_manifests={str(k):source})
    write(target/'jobs_manifest.json',manifest)
    write(work/'preparation.json',dict(status='prepared_not_submitted',task=task,snn_case=case,account=account,
        original_native_proof_sha256=sha(proof_path),source_bundle_sha256=sha(bundle),
        preserved_neuronal_files=len(source['retained_neuronal_sha256']),plan_batches=len(plan['batches']),
        transported_arrays_exact=True,isolated_imports_passed=True,human_data_uploaded=False,
        prior_scope_seconds=used,forecast_seconds=forecast,wall_cap_seconds=budget,
        registered_settings=candidates(),scope='Internal R1 search; no claim of human acceptance or final independent evaluation'))
    return dict(jobs=str((target/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--account',choices=ACCOUNTS,required=True)
    p.add_argument('--part',required=True);p.add_argument('--qualification-proof',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.bank,a.account,a.part,a.qualification_proof)))
