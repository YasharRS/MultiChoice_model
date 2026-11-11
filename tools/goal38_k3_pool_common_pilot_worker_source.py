"""Build the protected K3 pool-common pilot from the proven dual-device worker."""

import ast
from hashlib import sha256
from pathlib import Path

from tools.goal38_paired_recurrence_worker_source import render as render_paired_worker


ROOT = Path(__file__).resolve().parents[1]
MODULE = "behavioral/research/goal38_k3_pool_common_pilot_gpu.py"
PAIRED_WORKER_SHA256 = "4f2eea1a719a85f1e57a23f562c62f8b2e475b53629855c821fcf6bdb3454e28"
ARCHIVED_TRANSPORT = "behavioral/research/goal38_pool_common_cuda.py"
ARCHIVED_TRANSPORT_SHA256 = "0d1b0a81d45dd97571bb828c074b2573eb9c04d2ca41633b19f75fcf6536feb8"
RHO = 1 / 239


TRANSPORT_PROOF = """from hashlib import sha256
from decision.goal38_pool_common_sensory import FORCE_EVENT, PRIVATE, mode_table

RHO = 1 / 239
TRANSPORT_SHA256 = '0d1b0a81d45dd97571bb828c074b2573eb9c04d2ca41633b19f75fcf6536feb8'


def checked_transport(receipt_path, schedule, modes, cfg, rho):
    \"""Check the exact serialized Hz and mode arguments after parameter readback.\"""
    receipt = read(receipt_path)
    packed_hz = schedule.packed(cfg)
    expected = {'wang_stimulus_rates.values': packed_hz, 'wang_pool_common_modes.values': modes}
    timed = [row for row in receipt['arrays'] if row['kind'] == 'TimedArray']
    if (receipt['status'] != 'device_run_completed_readback_verified' or len(timed) != len(expected)
            or {row['variable'] for row in timed} != set(expected)):
        raise ValueError('Exactly two independently named native TimedArray arguments required')
    checks = {}
    for row in timed:
        name = row['variable']
        value = expected[name]
        payload = value.tobytes(order='C')
        digest = sha256(payload).hexdigest()
        if (row['shape'] != list(value.shape) or row['dtype'] != 'float64' or row['bytes'] != len(payload)
                or row['sha256'] != digest or row['exact_official_serialized_bytes'] is not True):
            raise ValueError('Actual serialized TimedArray differs: ' + name)
        checks[name] = {'sha256': digest, 'shape': list(value.shape), 'dtype': 'float64'}
    if np.any((modes == FORCE_EVENT) & (packed_hz == 0.)):
        raise ValueError('The pool-common program forced a spike at zero sensory rate')
    mode_by_pool = modes.reshape(modes.shape[0], cfg.batch_size, cfg.n_choices + 1)
    if np.any(mode_by_pool[:, :, -1] != PRIVATE) or (rho == 0. and np.any(modes != PRIVATE)):
        raise ValueError('Neutral replay or nonselective population received a nonprivate mode')
    return dict(rho=rho, conditional_shared_pool_volleys=(mode_by_pool == FORCE_EVENT).sum(axis=0).tolist(),
                scheduled_pool_switches=(mode_by_pool != PRIVATE).sum(axis=0).tolist(),
                timed_arrays=checks, exact_runtime_parameter_readback=True,
                events_are_mode_program_counts_not_neural_spikes=True)


"""


CHANGES = (
    ("Run the registered same-input OFF trajectories on two physical GPUs.",
     "Run the protected K3 pool-common sensory pilot on two physical GPUs."),
    ("from behavioral.research.paired_recurrence_bank import (",
     "from behavioral.research.goal38_k3_pool_common_pilot_input import ("),
    ("from decision.config import WangConfig\n\n\n",
     "from decision.config import WangConfig\n" + TRANSPORT_PROOF),
    ("'decision.recurrence_ablation_validation_iofix'", "'decision.protected_kinetic_validation'"),
    (
        """        import brian2 as br
        from decision.recurrence_ablation import build_recurrence_network as build_extended_network
        from decision.standalone_argument_readback import run_verified_argument_transport
        from decision.inputs import RateSchedule
        model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=temp/'native')
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
        model.run();br.device.build(directory=str(temp/'native'),run=False)
        write(folder/'compiled.json',dict(physical_pci=pci,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict(),gate_path=result['gate_path'],gate_sha256=result['gate_sha256']))""",
        """        import brian2 as br
        from behavioral.research import goal38_pool_common_cuda as archived_transport
        from decision.inputs import RateSchedule

        if sha(Path(archived_transport.__file__)) != TRANSPORT_SHA256:
            raise ValueError('Original qualified pool-common compile and transport source differs')
        physical = capsule.batch_input(plan['batches'][0], cfg)[3]
        model, mode, monitors, compiled = archived_transport.compiled_graph(cfg, physical, temp/'native')
        if monitors:
            raise ValueError('Unexpected graph monitors in full image pilot')
        write(folder/'compiled.json', dict(compiled, physical_pci=pci,
            visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], gate_path=result['gate_path'],
            gate_sha256=result['gate_sha256']))""",
    ),
    (
        """            native_start=time.monotonic()
            receipt=root/'argument_receipts'/(destination.relative_to(root).as_posix().replace('/','__')+'.json')
            run_verified_argument_transport(br.device,model.run_args(RateSchedule(schedule),parameters),receipt_path=receipt,results_directory='current_results',with_output=False)
            native_end=time.monotonic()""",
        """            if parameters != physical:
                raise ValueError('The protected t11 circuit changed between batches')
            rates = RateSchedule(schedule, dt_ms=cfg.dt_ms)
            rho = RHO if batch['phase'] == DATA_PHASE else 0.
            modes = mode_table(cfg, rates, rho)
            receipt = root/'argument_receipts'/(destination.relative_to(root).as_posix().replace('/','__')+'.json')
            native_start = time.monotonic()
            archived_transport.execute(model, mode, physical, rates, modes, receipt, 'current_results')
            native_end = time.monotonic()
            transport = checked_transport(receipt, rates, modes, cfg, rho)""",
    ),
    (
        """            metadata['runtime_argument_receipt']=dict(relative_path=receipt.relative_to(root).as_posix(),sha256=sha(receipt))""",
        """            metadata['runtime_argument_receipt'] = dict(relative_path=receipt.relative_to(root).as_posix(), sha256=sha(receipt))
            metadata['pool_common_mode_transport'] = transport""",
    ),
    ("schema='intrinsic_wang_gpu_report_v1'", "schema='goal38_K3_t11_pool_common_gpu_report_v1'"),
    (
        """        circuit_variant='true_recurrence_transmission_runtime_v30',sensory_kind='prepared_evidence_capsule',native_execution=BACKEND,
        reference_circuit_parameters=plan['batches'][0]['setting']['circuit'],varied_sensory_parameters=[],repeated_scope=plan['coverage'].get('scope','full_clean_noisy_evaluation'))""",
        """        circuit_variant=job['circuit_variant'],sensory_kind='protected_t11_pool_common',native_execution=BACKEND,
        reference_circuit_parameters=plan['batches'][0]['setting']['circuit'],
        varied_sensory_parameters=['pool_common_rho'], pool_common_rho=RHO,
        repeated_scope=plan['coverage'].get('scope','ownTRAIN_exact_repeat'))""",
    ),
    (
        """        if len(report['gpu_preflight']['gpu'].strip().splitlines())<2:raise ValueError('Two physical GPUs required; no serial or CPU fallback')
        code_root=Path(__file__).resolve().parents[2];source=(code_root/job['evidence_capsule']['relative_directory']).resolve()""",
        """        devices = report['gpu_preflight']['gpu'].strip().splitlines()
        if len(devices) != 2 or not all('T4' in row for row in devices) or 'V12.8.93' not in report['gpu_preflight']['nvcc']:
            raise ValueError('Two physical T4 GPUs and pinned CUDA 12.8.93 are required')
        code_root = Path(__file__).resolve().parents[2]
        if Path(validation_dir).resolve() != code_root/'validation_evidence/protected_kinetics':
            raise ValueError('Exact protected t11 CPU fixture directory required')
        source = (code_root/job['evidence_capsule']['relative_directory']).resolve()""",
    ),
    ("Completed native data count differs from the paired shard",
     "Completed pool-common image count differs from the protected repeat shard"),
)


def render(root=ROOT):
    """Verify the exact prior scientific executor and adapt only this worker."""
    payload = render_paired_worker(root)
    if sha256(payload).hexdigest() != PAIRED_WORKER_SHA256:
        raise ValueError("Paired recurrence executor differs from the successfully run source")
    source = payload.decode("utf-8")
    for original, replacement in CHANGES:
        if source.count(original) != 1:
            raise ValueError(f"Expected one scoped paired-worker adaptation: {original[:80]!r}")
        source = source.replace(original, replacement)
    ast.parse(source, filename=MODULE)
    return source.encode("utf-8")
