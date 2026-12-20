"""Prepare one private exact-t11 CPU/CUDA control; no human records uploaded."""
import base64, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_nmda_charge_nominal_jobs import BOOT
from tools.kaggle_parallel_vision import write_json

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

old = json.loads((ROOT/'dist/kaggle_parallel_vision/goal35-class-column-20261105t113200z/jobs_manifest.json').read_text())['jobs'][0]
control = ROOT.parent/'work/pooled_human_fit_20261105_v35/exact_t11_cpu_control_02'
review = json.loads((control.parent/'exact_t11_cpu_review_01.json').read_text())
assert review['status'] == 'cpu_isolation_verified_cuda_pending'
for name, key in [('fixture.npz','fixture_sha256'), ('snapshot.npz','snapshot_sha256'), ('parameters.json','parameters_sha256')]:
    assert sha(control/name) == review[key]
assert sha(old['bundle_path']) == old['bundle_sha256']
stamp = datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%Sz')
run = 'goal35-t11-cuda-control-'+stamp
dist, work = ROOT/'dist/kaggle_parallel_vision'/run, ROOT.parent/'work/kaggle_parallel_vision'/run
dist.mkdir(parents=True, exist_ok=False); work.mkdir(parents=True, exist_ok=False)
directory = dist/'wang-g35-t11-control'; directory.mkdir()
job = dict(old)
job.update(job='wang-g35-t11-control', directory=str(directory), run_id=run,
    kernel_slug='yasharrs/wang-g35-t11-control-'+stamp, stage='exact_t11_technical_cpu_cuda_control',
    tasks=['3class'], expected_version_number=1, new_native_image_paths=0, human_fitting=False)
payload = {p.name: base64.b64encode(p.read_bytes()).decode('ascii') for p in control.iterdir() if p.is_file()}
worker = base64.b64encode((ROOT/'tools/run_goal35_t11_cuda_control.py').read_bytes()).decode('ascii')
prefix = BOOT.split('import behavioral.research.nmda_charge_nominal as worker')[0]
tail = '''\nimport base64, os\nref=root/'cpu_control';ref.mkdir()\nfor name,raw in CONTROL.items():(ref/name).write_bytes(base64.b64decode(raw))\nworker_path=root/'exact_t11_worker.py';worker_path.write_bytes(base64.b64decode(WORKER))\nfor gpu in (0,1):\n    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(code))\n    result=subprocess.run([sys.executable,str(worker_path),'--reference',str(ref),'--output',str(output/('gpu'+str(gpu)))],env=env,check=False)\n    if result.returncode:raise RuntimeError('Exact t11 CUDA comparison failed on GPU '+str(gpu))\nprint('WANG_FINISHED '+json.dumps(dict(status='complete',new_image_paths=0,human_fit_accepted=False)),flush=True)\n'''
body='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\nCONTROL = '+repr(payload)+'\nWORKER = '+repr(worker)+'\n'+prefix+tail
notebook=directory/'exact_t11_control.ipynb'
write_json(notebook,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=[dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
job['notebook_sha256']=sha(notebook)
metadata=json.loads((Path(old['directory'])/'kernel-metadata.json').read_text())
metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=notebook.name)
write_json(directory/'kernel-metadata.json',metadata); write_json(directory/'job-spec.json',job)
manifest=dist/'jobs_manifest.json'
write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=job['round_id'],stage=job['stage'],jobs=[job]))
write_json(work/'preparation.json',dict(status='prepared_not_submitted',manifest=str(manifest),manifest_sha256=sha(manifest), cpu_review=review, worker_sha256=sha(ROOT/'tools/run_goal35_t11_cuda_control.py'), human_data_uploaded=False))
print(json.dumps({'run':run,'jobs':str(manifest),'state':str(work/'deployment.json')}))
