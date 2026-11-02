"""Add only explicit capsule/plan imports to the verified full-Wang worker."""
import ast,hashlib
from pathlib import Path

PARENT_SHA256='c08836cabd41e28f044a2dd5eff829b706dc93e2c428472f8cc9700e6980a45a'


def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Qualified native parent changed')
    text=raw.decode('utf-8').replace('bridge.human_bridge_capsule','bridge.drive_time_capsule').replace('HumanBridgeEvidenceCapsule','DriveTimeEvidenceCapsule').replace('behavioral.research.human_bridge_plan','behavioral.research.drive_time_native_plan').replace("BACKEND='two_gpu_human_bridge_v1'","BACKEND='two_gpu_drive_time_connector_v1'")
    before,after=ast.parse(raw),ast.parse(text)
    left={n.name:ast.dump(n,include_attributes=False) for n in before.body if isinstance(n,ast.FunctionDef)}
    right={n.name:ast.dump(n,include_attributes=False) for n in after.body if isinstance(n,ast.FunctionDef)}
    if left!=right:raise ValueError('A native stepping, replay, control, save or process function changed')
    return text.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];target=root/'behavioral/research/drive_time_native_gpu.py'
    if target.exists():raise FileExistsError('Never replace a prepared native worker')
    target.write_bytes(derive_gpu((root/'behavioral/research/human_bridge_gpu.py').read_bytes()))
    print('All native function ASTs remain byte-for-byte-equivalent after parsing; only capsule/plan/backend module hooks differ.')
