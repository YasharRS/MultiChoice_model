"""Keep every validated Wang worker function unchanged; only imports differ."""
import ast
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from tools.drive_time_native_source import PARENT_SHA256


def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:
        raise ValueError('Qualified original full-Wang worker changed')
    text=raw.decode('utf-8').replace('bridge.human_bridge_capsule','bridge.drive_time_capsule').replace('HumanBridgeEvidenceCapsule','DriveTimeEvidenceCapsule').replace('behavioral.research.human_bridge_plan','behavioral.research.drive_matched_native_plan').replace("BACKEND='two_gpu_human_bridge_v1'","BACKEND='two_gpu_drive_matched_connector_v1'")
    functions=lambda source:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    if functions(raw)!=functions(text):
        raise ValueError('A neuron/replay/stepping/save/process function changed')
    return text.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];target=root/'behavioral/research/drive_matched_native_gpu.py'
    if target.exists():
        raise FileExistsError('Keep each native worker version immutable')
    target.write_bytes(derive_gpu((root/'behavioral/research/human_bridge_gpu.py').read_bytes()))
