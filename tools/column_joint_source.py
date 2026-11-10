"""Derive input-only hooks from the retained, proven two-device executor."""
import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path


def verify_notebook_job(notebook, job):
    """Check the published JOB contract without executing notebook code."""
    raw = Path(notebook).read_bytes()
    if hashlib.sha256(raw).hexdigest() != job['notebook_sha256']:
        raise ValueError('Notebook bytes differ from the registered digest')
    cells = json.loads(raw)['cells']
    encoded = []
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        source = cell['source']
        for node in ast.parse(''.join(source)).body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'JOB'):
                continue
            for call in ast.walk(node.value):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name) and call.func.value.id == 'base64'
                        and call.func.attr == 'b64decode' and len(call.args) == 1
                        and not call.keywords and isinstance(call.args[0], ast.Constant)
                        and isinstance(call.args[0].value, str)):
                    encoded.append(call.args[0].value)
    if len(encoded) != 1:
        raise ValueError('Notebook must contain one encoded JOB literal')
    embedded = json.loads(lzma.decompress(base64.b64decode(encoded[0], validate=True)))
    if embedded != {key: value for key, value in job.items() if key != 'notebook_sha256'}:
        raise ValueError('Notebook JOB literal differs from its registered execution job')


def worker(root):
    text=(Path(root)/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8')
    changes={
        'behavioral.research.class_shared_coupling_input':'behavioral.research.column_joint_input',
        'behavioral.research.class_shared_coupling_plan':'behavioral.research.column_joint_plan',
        'two_gpu_class_shared_coupling_v33':'two_gpu_precontrast_column_joint_v1',
        'class_shared_transfer_fixed_intrinsic_v33':'precontrast_column_joint_fixed_intrinsic_v1',
        "['mix','gain','temporal_tilt']":"varied_inputs",
        "    plan=job['native_plan'];allocation=dispatch(plan)\n    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not False or job.get('coupling_fitting') is not True or":
        "    plan=job['native_plan'];allocation=dispatch(plan)\n    varied_inputs=job.get('varied_sensory_parameters',['relative_class_columns','gain','contrast'])\n    changes_connector='relative_class_columns' in varied_inputs\n    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not False or job.get('coupling_fitting') is not changes_connector or",
        'recurrent_fitting=False,coupling_fitting=True,human_fitting=False':
        'recurrent_fitting=False,coupling_fitting=changes_connector,human_fitting=False'}
    changes[
        "        model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=temp/'native')\n"
        "        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]\n"
        "        model.run();br.device.build(directory=str(temp/'native'),run=False)\n"
    ] = (
        "        from decision.cuda_toolchain import configure_brian2cuda, build_with_verified_standard\n"
        "        compiler_setup=configure_brian2cuda(br)\n"
        "        model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=temp/'native')\n"
        "        model.run();compile_check=build_with_verified_standard(br.device,temp/'native',run=False)\n"
    )
    changes[
        "        write(folder/'compiled.json',dict(physical_pci=pci,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict(),gate_path=result['gate_path'],gate_sha256=result['gate_sha256']))\n"
    ] = (
        "        write(folder/'compiled.json',dict(physical_pci=pci,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict(),gate_path=result['gate_path'],gate_sha256=result['gate_sha256'],compiler_setup=compiler_setup,compile_check=compile_check))\n"
    )
    original=text
    for old,new in changes.items():
        if old not in text:raise ValueError('Retained input hook changed: '+old)
        text=text.replace(old,new)
    reverse=text
    for old,new in reversed(list(changes.items())):reverse=reverse.replace(new,old)
    if reverse!=original:raise ValueError('Numerical executor changed beyond declared input hooks')
    return text.encode('utf-8')


def verify(root):
    root=Path(root);expected=worker(root)
    actual=(root/'behavioral/research/column_joint_gpu.py').read_bytes()
    if actual!=expected:raise ValueError('New worker differs from the retained numerical executor')
    return True
