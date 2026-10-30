"""Prepare one bounded private two-GPU fidelity/timing probe on the free account."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile,zlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from decision.extended_validation import source_hashes
from tools.build_human_pilot import source_bundle,notebook_code,isolated_import_check
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.build_wang_jobs import PACKAGES,REFERENCE_SHA256
from tools.prepare_t4_vision_retry import GPU_IMAGE


def build(round_id,cpu_gate,account='yshahir',profile=None):
    profiles=dict(yasharrs='yasharrs',yasharrshahir='personal',yshahir='yshahir',thisisyrs='thisisyrs')
    if account not in profiles or profile not in (None,profiles[account]):raise ValueError('Explicit isolated account/profile required')
    profile=profiles[account]
    cpu_gate=Path(cpu_gate);gate=read(cpu_gate/'report.json')
    if not gate['passed'] or gate['source_hashes']!=source_hashes():raise ValueError('Current full-neuron CPU parity required')
    used,attempts=previous_costs(round_id,account);budget=min(3600,int(14400-used))
    if budget<1200:raise ValueError('Insufficient remaining four-hour account budget')
    run=round_id+'-dual-gpu-check';folder=ROOT/'dist/kaggle_parallel_vision'/run
    if folder.exists():raise FileExistsError('Do not rebuild or resubmit a prepared probe')
    folder.mkdir(parents=True);raw,source=source_bundle(3)
    with zipfile.ZipFile(io.BytesIO(raw)) as a:files={n:a.read(n) for n in a.namelist() if n!='source_manifest.json' and not n.startswith('validation_evidence/timed/')}
    for name in ('behavioral/research/__init__.py','behavioral/research/dual_gpu.py'):files[name]=(ROOT/name).read_bytes()
    files['validation_evidence/tunable/report.json']=(cpu_gate/'report.json').read_bytes()
    for case in gate['cases'].values():
        for spec in case['files'].values():
            p=cpu_gate/spec['path']
            if sha(p)!=spec['sha256']:raise ValueError('CPU fixture changed')
            files['validation_evidence/tunable/'+spec['path']]=p.read_bytes()
    source.update(files={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())},contains_human_data=False,human_outcomes_included=False,
        contains_vision_weights=False,full_neurons_per_replica=2000,neural_replicas_per_device=20,cpu_gate_sha256=sha(cpu_gate/'report.json'))
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as a:
        for n,b in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
            info=zipfile.ZipInfo(n,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;a.writestr(info,b)
    raw=memory.getvalue();bundle=folder/'source.zip';bundle.write_bytes(raw)
    isolated_import_check(raw,folder/'isolated_source',extra_modules=('behavioral.research.dual_gpu','decision.extended_validation'))
    digest=sha(bundle);data_slug='wang-source-dual-'+digest[:12];ref=account+'/wang-dual-check-'+round_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    job=dict(job='wang-dual-check',account=account,profile=profile,tasks=['3class','4class'],profiles=[],n_choices=3,run_id=run,round_id=round_id,
        stage='research_wang_dual_gpu_probe',directory=str(folder.resolve()),kernel_slug=ref,expected_version_number=1,
        bundle_input=dict(ref=account+'/'+data_slug,file_name='wang_source.bin',sha256=digest,version=1,is_private=True),
        expected_input_versions={data_slug:dict(owner=account,version=1)},expected_checkpoint_sha256={},bundle_path=str(bundle.resolve()),bundle_sha256=digest,
        original_reference_sha256=REFERENCE_SHA256,seed=1729,packages=PACKAGES,wall_seconds=budget,round_account_budget_seconds=14400,
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,gpu_required=True,requested_machine_shape='NvidiaTeslaT4',
        operation='dual_gpu_fidelity_timing',family='Two physical GPUs / full Wang replay and timing; no fitting',
        snn_training=False,human_data_uploaded=False,recurrent_fitting=False,scientific_preflight=dict(eligible=True))
    boot,execute=notebook_code();boot=boot.replace('vision_connected=True','vision_connected=False')
    execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.dual_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
    header='import json,zlib,base64,hashlib\nfrom pathlib import Path\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\n_sources=[p for p in Path("/kaggle/input").rglob("wang_source.bin") if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["bundle_sha256"]]\nif len(_sources)!=1:raise ValueError("Expected exact private source")\nBUNDLE_BASE64=base64.b64encode(_sources[0].read_bytes()).decode()\n'
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Full Wang dual-GPU probe\nUnchanged 20x2000 neurons per device, 0.1ms Euler float64. CPU/CUDA fidelity on each physical GPU, sequential/concurrent exact native replay, measured timing. No sensory-model or human fitting.'),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    for cell in notebook.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    path=folder/'probe.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    write(folder/'job-spec.json',job);write(folder/'kernel-metadata.json',dict(id=ref,title=ref.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],competition_sources=[],kernel_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    write(folder/'jobs_manifest.json',dict(schema='parallel_vision_jobs_v1',stage=job['stage'],run_id=run,round_id=round_id,jobs=[job],source_manifests={'probe':source}))
    return dict(jobs=str((folder/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--cpu-gate',type=Path,required=True)
    p.add_argument('--account',choices=('yasharrs','yasharrshahir','yshahir','thisisyrs'),default='yshahir');p.add_argument('--profile')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.cpu_gate,a.account,a.profile)))
