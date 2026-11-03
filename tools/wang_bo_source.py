"""Derive a truthful parameter-search executor; preserve every neuron function."""
import ast,hashlib
from pathlib import Path
from tools.drive_time_native_source import PARENT_SHA256


def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Qualified native template changed')
    text=raw.decode('utf-8').replace('bridge.human_bridge_capsule','bridge.wang_bo_capsule')
    text=text.replace('HumanBridgeEvidenceCapsule as EvidenceCapsule','EvidenceCapsule')
    text=text.replace('behavioral.research.human_bridge_plan','behavioral.research.wang_bo_plan')
    text=text.replace("BACKEND='two_gpu_human_bridge_v1'","BACKEND='two_gpu_native_Wang_BO_v29'")
    text=text.replace("job.get('recurrent_fitting') is not False","job.get('recurrent_fitting') is not True")
    text=text.replace("recurrent_fitting=False,human_fitting=False","recurrent_fitting=True,human_fitting=False")
    text=text.replace('optimized_circuit_parameters=[],',"optimized_circuit_parameters=['w_plus','inhibition_scale'],")
    text=text.replace("fixed_circuit_parameters=plan['batches'][0]['setting']['circuit'],", "reference_circuit_parameters=plan['batches'][0]['setting']['circuit'],varied_sensory_parameters=['gain','contrast'],")
    before={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    after={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    if set(before)!=set(after) or any(before[n]!=after[n] for n in before if n!='run_stage'):
        raise ValueError('Protected neuronal/stepping/save/replay/process function changed')
    if before['run_stage']==after['run_stage']:raise ValueError('Search metadata must explicitly declare intrinsic fitting')
    return text.encode('utf-8')


def write_worker(root):
    target=Path(root)/'behavioral/research/wang_bo_gpu.py'
    if target.exists():raise FileExistsError('Preserve prepared executor')
    target.write_bytes(derive_gpu((Path(root)/'behavioral/research/human_bridge_gpu.py').read_bytes()))
    return target

if __name__=='__main__':write_worker(Path(__file__).resolve().parents[1])
