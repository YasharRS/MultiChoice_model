"""Change only typed input/plan imports in the qualified full-Wang worker."""
import ast,hashlib

PARENT_SHA256='310844bb6e26bd74c6808ed3072f5fb72d6cf593e97172b00319ff405ed527ec'


def derive_gpu(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Qualified full-neuron executor changed')
    text=raw.decode('utf8').replace('bridge.drive_time_capsule','bridge.native_residual_capsule')
    text=text.replace('DriveTimeEvidenceCapsule','NativeResidualEvidenceCapsule')
    text=text.replace('behavioral.research.drive_time_native_plan','behavioral.research.native_residual_plan')
    text=text.replace("BACKEND='two_gpu_drive_time_connector_v1'","BACKEND='two_gpu_rank1_native_residual_v29'")
    functions=lambda source:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    if functions(raw)!=functions(text):raise ValueError('Stepping, controls, replay, saves or process functions changed')
    return text.encode('utf8')
