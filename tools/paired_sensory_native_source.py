"""Derive the K4 paired sensory worker from the verified pinned CUDA executor."""

import ast
import hashlib
from pathlib import Path


PARENT = "behavioral/research/temporal_contrast_gpu.py"
PARENT_SHA256 = "0087b9fed4c83593205a79b3c989c3d28c3f9535551fa643f1142ea2ee295cfc"
WORKER = "behavioral/research/paired_sensory_native_gpu.py"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Verified worker fragment changed: " + old[:80])
    return text.replace(old, new)


def derive(root):
    raw = (Path(root) / PARENT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_SHA256:
        raise ValueError("The verified native executor source changed")
    text = raw.decode("utf-8").replace("\r\n", "\n")
    doc_end = text.index('"""', 3) + 3
    text = '"""Full-spiking K4 t5/a1.5 with a paired schedule-only composition change."""' + text[doc_end:]
    text = replace_once(text, "from behavioral.research.temporal_contrast_input import batch_input,metadata_capsule,verify_fixed_parent",
                        """from behavioral.research.paired_sensory_native_input import (
    batch_input, metadata_capsule, verify_exact_a1p5_anchor, verify_masked_a1p5_anchor,
    EXACT_ANCHOR_PHASE, MASKED_ANCHOR_PHASE,
)
from behavioral.research.incumbent_precision_input import verify_fixed_parent, verify_current_anchor""")
    text = replace_once(text, "from behavioral.research.temporal_contrast_plan import PARENT_PHASE",
                        "from behavioral.research.paired_sensory_native_plan import PARENT_PHASE, CURRENT_PHASE, TECHNICAL_BATCHES")
    text = replace_once(text, "from behavioral.research.temporal_contrast_plan import dispatch,native_seed_for_job,STAGE,DATA_PHASE",
                        "from behavioral.research.paired_sensory_native_plan import BACKEND,CIRCUIT_VARIANT,dispatch,native_seed_for_job,DATA_PHASE")
    text = replace_once(text, "from behavioral.research.temporal_contrast_plan import load_capsule as EvidenceCapsule",
                        "from behavioral.research.paired_sensory_native_plan import load_capsule as EvidenceCapsule")
    text = replace_once(text, "BACKEND='two_gpu_precontrast_temporal_contrast_v1'\n\n\n", "")
    text = replace_once(text, "    write(Path(folder)/'batch.json',metadata);return metadata\n",
                        """    if batch['phase'] in (CURRENT_PHASE, EXACT_ANCHOR_PHASE):
        current = batch['phase'] == CURRENT_PHASE
        verifier = verify_current_anchor if current else verify_exact_a1p5_anchor
        path = Path(folder) / ('current_a1_verification.json' if current else 'exact_a1p5_R0_verification.json')
        write(path, verifier(raw, e, gain, job))
        metadata['artifacts'][path.name] = dict(bytes=path.stat().st_size, sha256=sha(path))
    elif batch['phase'] == MASKED_ANCHOR_PHASE:
        path = Path(folder) / 'masked_a1p5_R0_verification.json'
        with np.load(Path(folder) / 'selected_readout.npz', allow_pickle=False) as archive:
            readout = {name: archive[name] for name in archive.files}
        write(path, verify_masked_a1p5_anchor(raw, e, gain, valid, readout, job))
        metadata['artifacts'][path.name] = dict(bytes=path.stat().st_size, sha256=sha(path))
    write(Path(folder)/'batch.json',metadata);return metadata
""")
    text = replace_once(text, "    if complete and (seen!=set(range(len(plan['batches']))) or any(w['status']!='complete' for w in workers)):\n",
                        """    gates = {w.get('scientific_nominal_ineligible', False) for w in workers}
    expected = set(range(TECHNICAL_BATCHES if gates == {True} else len(plan['batches'])))
    if complete and (seen != expected or len(gates) != 1 or any(w['status'] != 'complete' for w in workers)):
""")
    text = replace_once(text, "        times=[]\n        for index in result['assigned_batches']:\n",
                        """        exact_index = allocation['exact_a1p5_anchor_index']
        exact_record = evaluate(exact_index, folder/'replay_exact_a1p5_R0')
        write(folder/'replay_exact_a1p5_R0.json', exact_record)
        for device in (0, 1):
            wait_file(root/'parallel_workers'/f'gpu{device}'/'replay_exact_a1p5_R0.json', deadline)

        masked_index = allocation['masked_a1p5_anchor_index']
        stage('masked_neutral_rng_replay', batch=masked_index)
        masked_record = evaluate(masked_index, folder/'replay_masked_a1p5_R0')
        write(folder/'replay_masked_a1p5_R0.json', masked_record)
        for device in (0, 1):
            other = root/'parallel_workers'/f'gpu{device}'
            wait_file(other/'replay_masked_a1p5_R0.json', deadline)
            proof = read(other/'replay_masked_a1p5_R0'/'masked_a1p5_R0_verification.json')
            if proof['status'] != 'verified':
                raise ValueError('Both devices must verify retained physical paths after masking')

        nominal_index = 4 + gpu
        nominal_record = evaluate(nominal_index, folder/'nominal_a1p5_control')
        with np.load(folder/'nominal_a1p5_control/selected_readout.npz', allow_pickle=False) as archive:
            choice, timeout = archive['choice'].copy(), archive['timeout'].copy()
        if gpu == 0:
            nominal = dict(background_crossings=int(np.count_nonzero(~timeout)))
        else:
            from behavioral.research.control_eligibility import preferred_response
            nominal = dict(preferred=preferred_response(plan['batches'][nominal_index]['items'], choice, cfg.n_choices))
        write(folder/'nominal_a1p5_gate.json', nominal)
        gate_paths = [root/'parallel_workers'/f'gpu{device}'/'nominal_a1p5_gate.json' for device in (0, 1)]
        for path in gate_paths:
            wait_file(path, deadline)
        background, preferred = (read(path) for path in gate_paths)
        eligible = background['background_crossings'] <= 1 and preferred['preferred']['eligible']
        result['scientific_nominal_ineligible'] = not eligible
        result['nominal_controls'] = dict(background, **preferred)
        write(folder/'result.json', result)
        times=[]
        for index in result['assigned_batches']:
            if not eligible and index >= TECHNICAL_BATCHES:
                continue
""")
    text = replace_once(text, "            else:record=evaluate(index,target)\n",
                        """            elif index == exact_index:
                shutil.copytree(folder/'replay_exact_a1p5_R0', target)
                record = dict(exact_record, replay_exact_a1p5_reused=True)
            elif index == masked_index:
                shutil.copytree(folder/'replay_masked_a1p5_R0', target)
                record = dict(masked_record, replay_masked_a1p5_reused=True)
            elif index == nominal_index:
                shutil.copytree(folder/'nominal_a1p5_control', target)
                record = dict(nominal_record, nominal_precheck_reused=True)
            else:record=evaluate(index,target)
""")
    text = replace_once(text, """    varied_inputs=job.get('varied_sensory_parameters',['relative_class_columns','gain','contrast'])
    changes_connector='relative_class_columns' in varied_inputs
    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not False or job.get('coupling_fitting') is not changes_connector or job['circuit_variant']!='precontrast_temporal_contrast_fixed_intrinsic_v1':
""", """    varied_inputs=['path_persistent_class_composition']
    changes_connector=False
    if (job.get('native_execution') != BACKEND or job.get('recurrent_fitting') is not False
            or job.get('coupling_fitting') is not False or job['circuit_variant'] != CIRCUIT_VARIANT
            or job.get('required_nvcc_version') != '12.8.93'
            or job.get('required_docker_image') != 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'
            or job.get('changed_parameters') != [] or job.get('varied_sensory_parameters') != varied_inputs):
""")
    text = replace_once(text, "        circuit_variant='precontrast_temporal_contrast_fixed_intrinsic_v1',sensory_kind=",
                        "        circuit_variant=CIRCUIT_VARIANT,sensory_kind=")
    text = replace_once(text, "        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')\n",
                        """        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')
        result['scientific_nominal_ineligible'] = workers[0]['scientific_nominal_ineligible']
        result['actual_native_image_paths'] = sum(b['n'] for b in result['batches'] if b['phase'] == DATA_PHASE)
        expected_paths = 0 if result['scientific_nominal_ineligible'] else plan['coverage']['native_data_paths']
        if result['actual_native_image_paths'] != expected_paths:
            raise ValueError('Incomplete exact paired candidate image support')
        report['scientific_status'] = 'native_control_infeasible' if result['scientific_nominal_ineligible'] else 'native_paths_complete'
""")
    text = replace_once(text, "                phase=DATA_PHASE if (root/'parallel_replay_approved.json').exists() else 'parallel_gpu_validation_and_compile'\n",
                        """                phase = 'parallel_gpu_validation_and_compile'
                if (root/'parallel_replay_approved.json').exists():
                    phase = 'paired_native_anchors_and_controls'
                    if all((f/'nominal_a1p5_gate.json').exists() for f in folders):
                        phase = DATA_PHASE
""")
    text = replace_once(text, "            replay_proof_sha256=sha(root/'parallel_replay_approved.json'),actual_extra_replay_paths_used_as_data=0))\n",
                        """            replay_proof_sha256=sha(root/'parallel_replay_approved.json'),
            masked_replay_proof_sha256={str(g): sha(root/'parallel_workers'/f'gpu{g}'/
                'replay_masked_a1p5_R0'/'masked_a1p5_R0_verification.json') for g in (0, 1)},
            actual_extra_replay_paths_used_as_data=0))
""")
    ast.parse(text)
    return text.encode("utf-8")


def verify(root):
    path = Path(root) / WORKER
    expected = derive(root)
    if path.read_bytes() != expected:
        raise ValueError("The paired-sensory worker differs from the declared pinned derivation")
    return dict(parent=PARENT, parent_sha256=PARENT_SHA256, worker=WORKER,
                worker_sha256=hashlib.sha256(expected).hexdigest())
