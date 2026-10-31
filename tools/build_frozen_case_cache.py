"""Prepare a private matched cache job only after its assigned account is idle.

The trained checkpoint is an exact-version notebook input, not retrained. All
scientific-round costs remain charged; preparation never submits a GPU job.
"""
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
import nbformat

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS
from tools.build_kernel_wang_jobs import scoped_costs
from tools.build_research_vision_jobs import SMOKE,supervised_body
from tools.prepare_t4_vision_retry import GPU_IMAGE

PROFILES=dict(yasharrs='yasharrs',yasharrshahir='personal',yshahir='yshahir',
              aahm18766='aahm18766',ibrainbytes='ibrainbytes')


def execution():
    body=supervised_body('train').replace('from vision.research_training import run',
                                          'from vision.frozen_case_cache import run')
    body=body.replace("out/'learning'","out/'feature_cache'").replace("out/'learning/progress.json'","out/'feature_cache/progress.json'")
    body=body.replace('training_result=result','feature_result=result').replace('VISION_TRAIN ','VISION_CACHE ')
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    result=SMOKE[:start]+body+SMOKE[end:]
    return result.replace("if report['status']!='complete':","if report['status'] not in ('complete','partial'):")


def isolated_imports(raw,vendor,directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
    for value,target in [(raw,directory),(vendor,directory/'_vendor')]:
        with zipfile.ZipFile(io.BytesIO(value)) as z:
            for name in z.namelist():
                if not (target/name).resolve().is_relative_to(target):raise ValueError('Unsafe isolated source member')
            z.extractall(target)
    code="""import sys,pathlib,importlib
p=pathlib.Path(sys.argv[1]).resolve();sys.path[:0]=[str(p/'_vendor'),str(p)]
import vision.frozen_case_cache,vision.frozen_cases
for name,module in list(sys.modules.items()):
 if name.split('.')[0] in ('vision','SpykeTorch') and getattr(module,'__file__',None):
  assert pathlib.Path(module.__file__).resolve().is_relative_to(p), 'Project import escaped source bundle: '+name
print('ISOLATED_FROZEN_CASE_IMPORTS_PASS')
"""
    result=subprocess.run([sys.executable,'-I','-c',code,str(directory)],cwd=directory,capture_output=True,text=True,timeout=60)
    (directory/'import_check.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode or 'ISOLATED_FROZEN_CASE_IMPORTS_PASS' not in result.stdout:
        raise ValueError('Isolated cache imports failed: '+result.stderr)


def build(inputs,account,part,round_id='20261031t201300z'):
    inputs=Path(inputs).resolve();audit=read(inputs)
    if audit['status']!='prepared_no_inference' or audit['schema']!='pinned_frozen_case_inputs_v1' or audit['human_data_included'] or audit['test_used_to_select_weights']:
        raise ValueError('Pinned non-human TRAIN nomination and original TEST reference required')
    if account not in PROFILES or not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):
        raise ValueError('Registered isolated GPU account and safe part required')
    if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789' for c in round_id):raise ValueError('Safe science round required')
    if sha(audit['review'])!=audit['review_sha256'] or sha(audit['test_proof'])!=audit['test_proof_sha256']:
        raise ValueError('Independent checkpoint or original feature review changed')
    used,attempts=scoped_costs(account)
    if used+3600>14400:raise ValueError('Assigned account cannot reserve another notebook in this shared round')
    run_id=round_id+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id
    if target.exists():raise FileExistsError('Never overwrite a prepared case cache')
    vendor,provenance=vendor_bundle(DEFAULT_VENDOR_ROOT);memory=io.BytesIO();files={}
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT/'vision').glob('*.py')):
            name='vision/'+path.name;value=path.read_bytes();z.writestr(name,value);files[name]=hashlib.sha256(value).hexdigest()
        z.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False,snn_training=False)))
    raw=memory.getvalue();isolation=ROOT.parent/'work'/('fc_'+hashlib.sha256(run_id.encode()).hexdigest()[:8])
    isolated_imports(raw,vendor,isolation)
    target.mkdir(parents=True);bundle=target/'source.zip';bundle.write_bytes(raw);(target/'vendor.zip').write_bytes(vendor)
    task=audit['task'];name='vision-cases-'+task[0]+'c';folder=target/name;folder.mkdir();slug=account+'/'+name+'-'+round_id
    job=dict(job=name,account=account,profile=PROFILES[account],tasks=[task],profiles=['gray_background'],
        run_id=run_id,round_id=round_id,stage='research_frozen_case_cache',operation='extract',
        family='Fixed original / physical-initial / trained SNN; shared Conv1/2; no training',
        directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions=INPUTS,
        expected_checkpoint_sha256={task:audit['expected_checkpoint_sha256']},expected_initial_parameter_sha256=audit['expected_initial_parameter_sha256'],
        trained_case=audit['trained_case'],train_sources_digest=audit['train_sources_digest'],expected_train_sources=audit['expected_train_sources'],
        reference_test=audit['reference_test'],expected_rows=audit['expected_rows'],preprocessing='gray_background',
        model_settings=audit['model_settings'],cases=audit['cases'],input_audit_sha256=sha(inputs),
        original_input_recipe_must_not_change=True,snn_training=False,human_data_uploaded=False,human_fit_accepted=False,
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),vendor_sha256=sha(target/'vendor.zip'),
        requested_machine_shape='NvidiaTeslaP100',gpu_required=True,wall_seconds=3600,save_reserve_seconds=300,
        round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        budget_related_rounds=['20261031t185643z','20261031t195413z','20261031t195654z','20261031t201300z'],
        no_automatic_retry=True,no_automatic_next_stage=True,temporal_bins=30,spatial_shape=[15,15],
        exact_trained_kernel_input=audit['trained_case']['ref']+'/1')
    code='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'+execution()
    ast.parse(code)
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen SNN case comparison\nShared lower layers; separate original, physical-threshold-only and learned Conv3. All ordered30 bins and15x15 geometry. TRAIN uses a fixed documented mask/JPEG recipe; original TEST images and original-case summaries must reproduce exactly. One/two independent GPU workers. No SNN/classifier training or human rows.'),
        nbformat.v4.new_code_cell(code)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=folder/'frozen_cases.ipynb';nbformat.write(nb,path);nbformat.validate(nb)
    if path.stat().st_size>950000:raise ValueError('Cache notebook exceeds Kaggle source size cap')
    job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,
        language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
        machine_shape='NvidiaTeslaP100',dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],
        kernel_sources=[job['exact_trained_kernel_input']],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=target/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage=job['stage'],run_id=run_id,
        round_id=round_id,jobs=[job],vendor_provenance=provenance,raw_human_upload=False))
    state=ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json'
    write(state.parent/'preparation.json',dict(status='prepared_not_submitted',inputs=str(inputs),inputs_sha256=sha(inputs),
        original_TEST_all_rows_must_match=True,independent_metadata_hash_required=True,shared_prefix_full_route_gate_required=True,
        isolated_imports_passed=True,source_bundle_sha256=sha(bundle),prior_shared_round_seconds=used,new_cap_seconds=3600))
    return dict(jobs=str(manifest.resolve()),state=str(state.resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--account',required=True);p.add_argument('--part',required=True);p.add_argument('--round-id',default='20261031t201300z')
    a=p.parse_args();print(json.dumps(build(a.inputs,a.account,a.part,a.round_id)))
