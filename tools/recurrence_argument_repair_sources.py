"""Immutable I/O-only derivative of the preserved failed recurrence canary."""
import ast
from pathlib import Path


def gate(root):
    source=(Path(root)/'decision/recurrence_ablation_validation.py').read_text(encoding='utf-8')
    original=source
    before="br.device.run(run_args=model.run_args(schedule,parameters),results_directory='run_'+name,with_output=False)"
    after="run_verified_argument_transport(br.device,model.run_args(schedule,parameters),receipt_path=root/(name+'_arguments.json'),results_directory='run_'+name,with_output=False)"
    if source.count(before)!=1:raise ValueError('Unknown original CUDA fixture dispatch')
    source=source.replace(before,after)
    source=source.replace('from .config import WangConfig','from .standalone_argument_readback import run_verified_argument_transport\nfrom .config import WangConfig')
    reverted=source.replace(after,before).replace('from .standalone_argument_readback import run_verified_argument_transport\n','')
    if ast.dump(ast.parse(reverted))!=ast.dump(ast.parse(original)):raise ValueError('Physical CUDA gate changed outside I/O')
    return source.encode('utf-8')


def worker(root):
    source=(Path(root)/'behavioral/research/recurrence_nominal.py').read_text(encoding='utf-8')
    source=source.replace("'decision.recurrence_ablation_validation'","'decision.recurrence_ablation_validation_iofix'")
    source=source.replace('from pathlib import Path','from pathlib import Path\nfrom decision.standalone_argument_readback import run_verified_argument_transport',1)
    before="br.device.run(run_args=model.run_args(schedule,ExtendedCircuit()),results_directory=phase,with_output=False)"
    after="run_verified_argument_transport(br.device,model.run_args(schedule,ExtendedCircuit()),receipt_path=folder/(phase+'_arguments.json'),results_directory=phase,with_output=False)"
    if source.count(before)!=1:raise ValueError('Unknown original native replay dispatch')
    source=source.replace(before,after)
    before="br.device.run(run_args=model.run_args(RateSchedule(tape),parameters),results_directory='nominal_current',with_output=False)"
    after="run_verified_argument_transport(br.device,model.run_args(RateSchedule(tape),parameters),receipt_path=path/'arguments.json',results_directory='nominal_current',with_output=False)"
    if source.count(before)!=1:raise ValueError('Unknown original nominal dispatch')
    source=source.replace(before,after)
    # Gate outputs previously remained in /kaggle/temp on subprocess failure.
    before="        subprocess.run(gate_command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(600,deadline-time.monotonic())))\n    shutil.copytree(temp/'gate',folder/'gate',ignore=shutil.ignore_patterns('cuda_build'))"
    after="        try:\n            gate_result=subprocess.run(gate_command,check=False,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(600,deadline-time.monotonic())))\n        finally:\n            if (temp/'gate').exists():shutil.copytree(temp/'gate',folder/'gate',ignore=shutil.ignore_patterns('cuda_build'))\n    if gate_result.returncode:raise RuntimeError('CUDA gate failed; all available gate artifacts preserved')"
    if source.count(before)!=1:raise ValueError('Unknown original gate-output preservation')
    source=source.replace(before,after)
    return source.encode('utf-8')


def builder(root):
    source=(Path(root)/'tools/build_recurrence_nominal_jobs.py').read_text(encoding='utf-8')
    changes=[
        ('from tools.recurrence_nominal_source import derive, materialize',
         'from tools.recurrence_argument_repair_sources import worker as derive, materialize'),
        ('research/TRUE_RECURRENCE_NATIVE_CONTROL_20261103_v29.json','research/TRUE_RECURRENCE_ARGUMENT_REPAIR_20261103_v29.json'),
        ('behavioral/research/recurrence_nominal.py','behavioral/research/recurrence_nominal_iofix.py'),
        ('20261031t201300z-recurrence-canary-','20261031t201300z-recurrence-iofix-'),
        ('work/vision_runtime/Scripts/python.exe','work/wang_runtime/Scripts/python.exe'),
        ('import decision.recurrence_ablation_validation as v;import behavioral.research.recurrence_nominal as n',
         'import decision.recurrence_ablation_validation_iofix as v;import behavioral.research.recurrence_nominal_iofix as n'),
        ("boot=boot.replace('behavioral.research.nmda_charge_nominal','behavioral.research.recurrence_nominal')",
         "boot=boot.replace('behavioral.research.nmda_charge_nominal','behavioral.research.recurrence_nominal_iofix')\n    boot=boot.replace(\"'brian2cuda==1.0b1'\",\"'brian2cuda==1.0b1','filelock==3.20.0'\")"),
        ("name=f'wang-recur-{k}c'","name=f'wang-recurio-{k}c'"),
        ("'/wang-recur-source-'","'/wang-recurio-source-'"),
        ("'recurrence_source.bin'","'recurrence_source_io.bin'"),
        ("'research_true_recurrence_nominal_control'","'research_true_recurrence_IO_repair'"),
        ("prior_GPU_costs=bind(BASE/'account_costs_after_nmda_fulltrain_01.json')","prior_GPU_costs=reg['prior_GPU_costs']"),
    ]
    for old,new in changes:
        if old not in source:raise ValueError('Unknown original builder shape: '+old)
        source=source.replace(old,new)
    return source.encode('utf-8')


def materialize(root):
    root=Path(root)
    for name,data in [('decision/recurrence_ablation_validation_iofix.py',gate(root)),
                      ('behavioral/research/recurrence_nominal_iofix.py',worker(root)),
                      ('tools/build_recurrence_nominal_iofix_jobs.py',builder(root))]:
        path=root/name
        if path.exists():
            if path.read_bytes()!=data:raise ValueError('Never overwrite an existing corrective source')
        else:path.write_bytes(data)
