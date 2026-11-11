"""Prepare private, bounded CUDA access probes for explicitly registered accounts.

This is hardware qualification, not a Wang experiment or human fit. No datasets,
tokens, human observations or SNN weights are included in the notebook.
"""
from pathlib import Path
import argparse
import ast
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import nbformat
from behavioral.pilot.common import sha, write
from tools.kaggle_parallel_vision import registered_profiles
from tools.kaggle_account_quota import account_profiles
from tools.prepare_t4_vision_retry import GPU_IMAGE


CUDA = r'''
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
__global__ void work(double* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { double x=1.+i*1e-9; for(int k=0;k<512;++k) x=x*1.000000001+1e-10; out[i]=x; }
}
int main() {
    try {
        int devices=0; check(cudaGetDeviceCount(&devices));
        if(devices<1) throw std::runtime_error("No real CUDA devices");
        for(int device=0;device<devices;++device) {
            check(cudaSetDevice(device)); const int n=1048576; double* out=nullptr;
            check(cudaMalloc(&out,n*sizeof(double))); unsigned long launches=0;
            auto start=std::chrono::steady_clock::now(); double elapsed=0;
            do { work<<<(n+255)/256,256>>>(out,n); check(cudaGetLastError());
                check(cudaDeviceSynchronize()); ++launches;
                elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            } while(elapsed<15.);
            double actual[2]; check(cudaMemcpy(actual,out,sizeof(double),cudaMemcpyDeviceToHost));
            double expected=1.; for(int k=0;k<512;++k) expected=expected*1.000000001+1e-10;
            if(!std::isfinite(actual[0]) || std::abs(actual[0]-expected)>1e-10)
                throw std::runtime_error("float64 numerical check failed");
            check(cudaFree(out));
            std::cout << "{\"device\":" << device << ",\"launches\":" << launches
                << ",\"seconds\":" << elapsed << ",\"float64_passed\":true}" << std::endl;
        }
    } catch(const std::exception& e) { std::cerr << e.what() << std::endl; return 2; }
}
'''


def worker(job):
    return '''import json, pathlib, shutil, subprocess, threading, time
from datetime import datetime, timezone
JOB = ''' + repr(job) + '''
CUDA = ''' + repr(CUDA) + '''
started=time.monotonic(); root=pathlib.Path('/kaggle/working'); stop=threading.Event()
def save(name,value):
    (root/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
def sample():
    command=['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits']
    with (root/'gpu_samples.jsonl').open('w') as stream:
        while not stop.is_set():
            try:
                rows=subprocess.check_output(command,text=True,timeout=8).strip().splitlines(); devices=[]
                for row in rows:
                    i,name,u,used,total=[v.strip() for v in row.split(',')]
                    devices.append(dict(index=int(i),name=name,utilization_percent=float(u),memory_used_bytes=int(used)*1048576,memory_total_bytes=int(total)*1048576))
                value=dict(schema='wang_gpu_telemetry_v1',ref=JOB['kernel_slug'],version_number=1,measured_at=datetime.now(timezone.utc).isoformat(),source='notebook_nvidia_smi',gpus=devices)
                stream.write(json.dumps(value)+'\\n');stream.flush();print('WANG_GPU '+json.dumps(value),flush=True)
            except Exception as exc:
                stream.write(json.dumps(dict(measurement_error=type(exc).__name__))+'\\n');stream.flush()
            stop.wait(2)
thread=None
try:
    if not shutil.which('nvidia-smi'): raise RuntimeError('NVIDIA driver tool unavailable; no CPU fallback')
    nvcc=shutil.which('nvcc')
    if nvcc is None and pathlib.Path('/usr/local/cuda/bin/nvcc').exists():nvcc='/usr/local/cuda/bin/nvcc'
    if nvcc is None:raise RuntimeError('nvcc unavailable; no CPU fallback')
    (root/'cuda_version.txt').write_text(subprocess.check_output([nvcc,'--version'],text=True,timeout=15))
    (root/'gpu_driver.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True,timeout=15))
    source=root/'probe.cu';source.write_text(CUDA)
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    print('GPU_ACCOUNT_PROBE compiling float64 kernel',flush=True)
    build=subprocess.run([nvcc,'-std=c++17','-O3','--fmad=false',str(source),'-o',str(root/'probe')],capture_output=True,text=True,timeout=120)
    (root/'compile_stdout.txt').write_text(build.stdout);(root/'compile_stderr.txt').write_text(build.stderr)
    build.check_returncode()
    print('GPU_ACCOUNT_PROBE measuring actual devices',flush=True)
    result=subprocess.run([str(root/'probe')],capture_output=True,text=True,timeout=90)
    (root/'cuda_stdout.txt').write_text(result.stdout);(root/'cuda_stderr.txt').write_text(result.stderr)
    result.check_returncode();devices=[json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if not devices or not all(d['float64_passed'] for d in devices):raise RuntimeError('No validated float64 CUDA execution')
    report=dict(status='passed',devices=devices,scope='CUDA/nvcc/float64 hardware qualification only; not Wang fidelity or human fitting')
except Exception as exc:
    report=dict(status='failed',error=type(exc).__name__+': '+str(exc),cpu_fallback=False)
finally:
    stop.set()
    if thread:thread.join(timeout=10)
    report.update(account=JOB['account'],ref=JOB['kernel_slug'],version=1,wall_seconds=time.monotonic()-started)
    save('gpu_access_report.json',report)
    remote=dict(JOB,notebook_wall_seconds=time.monotonic()-started);save('remote_job_manifest.json',remote)
    print('GPU_ACCOUNT_PROBE_FINISHED '+json.dumps(report),flush=True)
if report['status']!='passed':raise RuntimeError('GPU qualification failed; see saved report, no retry')
'''


def build(round_id, accounts):
    profiles = registered_profiles()
    assignments = account_profiles(profiles)
    if not re.fullmatch(r'[a-z0-9]+', round_id) or not accounts or len(set(accounts)) != len(accounts):
        raise ValueError('Unique registered accounts and a safe phase identifier required')
    run_id = round_id + '-account-gpu-probes'
    target = ROOT / 'dist/kaggle_parallel_vision' / run_id
    if target.exists():
        raise FileExistsError('Do not replace or automatically retry qualification')
    for account in accounts:
        if account not in assignments:
            raise ValueError('Explicit isolated registered account required')
        if len('gpu-qualification-' + account + '-' + round_id) > 50:
            raise ValueError('Account/phase identifier makes the Kaggle title longer than 50 characters')
    jobs = []
    for account in accounts:
        name = 'gpu-qualification-' + account
        folder = target / name
        job = dict(job=name, account=account, profile=assignments[account], kernel_slug=account+'/'+name+'-'+round_id,
            run_id=run_id, round_id=round_id, stage='gpu_account_qualification', tasks=[], profiles=[],
            directory=str(folder.resolve()), expected_input_versions={}, wall_seconds=300,
            round_account_budget_seconds=14400, family='Real CUDA and float64 access; no scientific model',
            expected_version_number=1, snn_training=False, human_data_uploaded=False,
            no_automatic_retry=True, no_automatic_next_stage=True, gpu_required=True)
        source = worker(job)
        ast.parse(source)
        folder.mkdir(parents=True)
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# GPU account qualification\nPrivate 5-minute maximum. CUDA compilation, float64 numerical check and measured device utilization. No human observations, vision training or Wang simulation.'),
            nbformat.v4.new_code_cell(source)], metadata={'kernelspec': {
                'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
        path=folder/'gpu_access.ipynb';nbformat.write(notebook,path)
        job['notebook_sha256']=sha(path)
        write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
            code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,
            enable_tpu=False,enable_internet=True,dataset_sources=[],kernel_sources=[],competition_sources=[],
            machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=target/'jobs_manifest.json'
    write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run_id,round_id=round_id,stage='gpu_account_qualification',jobs=jobs))
    return dict(jobs=str(manifest),state=str(ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-id',required=True)
    selection=parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--accounts',nargs='+')
    selection.add_argument('--all-accounts',action='store_true',help='Probe every registered compute/backup account, including personal aliases')
    args=parser.parse_args(argv);print(json.dumps(build(args.round_id,args.accounts if args.accounts else list(account_profiles()))))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
