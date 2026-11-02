"""Keep all neuron/save/replay/process functions byte-for-AST unchanged."""
import ast,hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.drive_time_native_source import PARENT_SHA256

def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Qualified original worker changed')
    text=raw.decode('utf-8').replace('bridge.human_bridge_capsule','bridge.drive_time_capsule').replace('HumanBridgeEvidenceCapsule','DriveTimeEvidenceCapsule').replace('behavioral.research.human_bridge_plan','behavioral.research.native_precision_plan').replace("BACKEND='two_gpu_human_bridge_v1'","BACKEND='two_gpu_fixed_parameter_precision_v1'")
    functions=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    if functions(raw)!=functions(text):raise ValueError('A protected neuron/replay/stepping/save/process function changed')
    return text.encode('utf-8')

if __name__=='__main__':
    p=ROOT/'behavioral/research/native_precision_gpu.py'
    if p.exists():raise FileExistsError('Preserve immutable worker')
    p.write_bytes(derive_gpu((ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes()))
