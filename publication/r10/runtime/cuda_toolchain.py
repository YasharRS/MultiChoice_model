import base64,hashlib,io,json,os,platform,re,shutil,subprocess,sys,time,traceback,zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from datetime import datetime,timezone
ROOT=Path('/kaggle/working')
TEMP=Path('/kaggle/temp/unit_causal_wang_all01_bootstrap')
TEMP.mkdir(parents=True,exist_ok=True)
CUDA_REDIST='https://developer.download.nvidia.com/compute/cuda/redist/'
CUDA_VERSION='12.8.93'
CUDA_ARCHIVES=[['cuda_nvcc', '12.8.93', 79015464, '9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3'], ['cuda_cudart', '12.8.90', 1354240, '8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68'], ['cuda_cccl', '12.8.90', 928524, '0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b'], ['libcurand', '10.3.9.90', 88606668, '32a5ec30be446c1b7228d1bc502b2f029cc8b59a5e362c70d960754fa646778b'], ['cuda_profiler_api', '12.8.90', 16180, 'f97b3779e909caa5edf56606432ec1dd3173a5d3d503ef39f367467dbdb006b7']]
CUDA_SMOKE='\n#include <cuda_runtime.h>\n#include <cuda_profiler_api.h>\n#include <curand.h>\n#include <curand_kernel.h>\n#include <thrust/device_vector.h>\n#include <cstdio>\n\n__global__ void probe(int *value) { *value = 128; }\n\nint main() {\n    int n = 0, runtime = 0, version = 0, host = 0;\n    char pci[64] = {};\n    int *device = nullptr;\n    if (cudaGetDeviceCount(&n) != cudaSuccess || n != 1) return 2;\n    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || runtime != 12080) return 3;\n    if (curandGetVersion(&version) != CURAND_STATUS_SUCCESS) return 4;\n    if (cudaDeviceGetPCIBusId(pci, sizeof pci, 0) != cudaSuccess) return 5;\n    if (cudaMalloc(&device, sizeof host) != cudaSuccess) return 6;\n    probe<<<1, 1>>>(device);\n    if (cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess || host != 128) return 7;\n    if (cudaFree(device) != cudaSuccess) return 8;\n    std::printf("%s %d %d\\n", pci, runtime, version);\n}\n'

def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def _cuda_run(command, *, timeout, env=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{Path(command[0]).name} failed ({result.returncode}): {detail[-2500:]}")
    return result.stdout.strip()

def _cuda_fetch(root, row):
    key, version, size, expected = row
    archive = f"{key}-linux-x86_64-{version}-archive.tar.xz"
    destination = root / archive
    digest = hashlib.sha256()
    count = 0
    with urlopen(f"{CUDA_REDIST}{key}/linux-x86_64/{archive}", timeout=90) as source, destination.open("xb") as stream:
        while (block := source.read(1024 * 1024)):
            count += len(block)
            if count > size:
                raise ValueError(f"Unexpected CUDA archive size for {key}")
            digest.update(block)
            stream.write(block)
    if count != size or digest.hexdigest() != expected:
        raise ValueError(f"CUDA archive size or SHA-256 differs for {key}")
    return destination

def _cuda_install(prefix):
    with TemporaryDirectory(dir=prefix.parent, prefix="cuda-setup-") as temp:
        work = Path(temp)
        stage = work / "toolkit"
        stage.mkdir()
        with ThreadPoolExecutor(max_workers=2) as threads:
            for archive in threads.map(lambda row: _cuda_fetch(work, row), CUDA_ARCHIVES):
                _cuda_run(["tar", "-xJf", str(archive), "--strip-components=1", "-C", str(stage)], timeout=180)
                archive.unlink()
        if not (stage / "lib64").exists():
            (stage / "lib64").symlink_to("lib", target_is_directory=True)
        required = ("bin/nvcc", "include/cuda_runtime.h", "include/cuda_profiler_api.h",
                    "include/thrust/device_vector.h", "include/curand.h", "lib64/libcurand.so")
        if not all((stage / name).is_file() for name in required):
            raise RuntimeError("NVIDIA toolkit files needed by Brian2CUDA are incomplete")
        stage.rename(prefix)

def _cuda_prepend(name, value):
    old = os.environ.get(name, "").split(os.pathsep)
    os.environ[name] = os.pathsep.join([str(value), *(item for item in old if item and item != str(value))])

def prepare_kaggle_cuda(output, temporary):
    """Select exact nvcc or install the NVIDIA redistributables into scratch."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Use a Linux x86_64 Kaggle session with GPU T4 x2")
    gpu = _cuda_run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], timeout=20)
    devices = [line.split(",", 1) for line in gpu.splitlines()]
    if len(devices) != 2 or any(len(d) != 2 or "T4" not in d[1] for d in devices):
        raise RuntimeError("Select GPU T4 x2 in Kaggle Settings")

    temporary, output = Path(temporary), Path(output)
    temporary.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    overlay = temporary / ("wang-cuda-" + CUDA_VERSION)
    current = shutil.which("nvcc")
    alternatives = [Path(current).parent.parent] if current else []
    alternatives.extend((Path("/usr/local/cuda-12.8"), overlay))
    toolkit = None
    for path in alternatives:
        candidate = path / "bin" / "nvcc"
        if candidate.is_file() and f"V{CUDA_VERSION}" in _cuda_run([str(candidate), "--version"], timeout=20):
            toolkit = path
            break
    if toolkit is None:
        if overlay.exists():
            raise RuntimeError("The private scratch CUDA toolkit is incomplete")
        print("Preparing NVIDIA CUDA 12.8.93 in session scratch ...", flush=True)
        _cuda_install(overlay)
        toolkit = overlay

    for name in ("CUDA_PATH", "CUDA_HOME"):
        os.environ[name] = str(toolkit)
    _cuda_prepend("PATH", toolkit / "bin")
    for name in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        _cuda_prepend(name, toolkit / "lib64")

    nvcc = _cuda_run(["nvcc", "--version"], timeout=20)
    if f"V{CUDA_VERSION}" not in nvcc:
        raise RuntimeError("The pinned compiler could not be activated")
    print(nvcc, gpu, sep="\n", flush=True)
    with TemporaryDirectory(dir=temporary, prefix="cuda-probe-") as temp:
        root = Path(temp)
        source, binary = root / "probe.cu", root / "probe"
        source.write_text(CUDA_SMOKE, encoding="utf-8")
        _cuda_run(["nvcc", "-std=c++17", "-arch=sm_75", str(source), "-lcurand", "-o", str(binary)], timeout=180)
        receipts = []
        for index, name in devices:
            device_env = dict(os.environ, CUDA_VISIBLE_DEVICES=index.strip())
            pci, runtime, curand = _cuda_run([str(binary)], timeout=35, env=device_env).split()
            receipts.append(dict(index=int(index), name=name.strip(), pci=pci, runtime=int(runtime), curand=int(curand)))
        if len({receipt["pci"] for receipt in receipts}) != 2:
            raise RuntimeError("The probe did not reach two physical T4 GPUs")
    proof = dict(nvcc=nvcc, toolkit=str(toolkit), nvidia_redistributable=toolkit == overlay, devices=receipts)
    (output / "cuda_toolchain_probe.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print("CUDA_TOOLCHAIN_PROBE_OK", json.dumps(receipts), flush=True)
    return proof
