"""Five registered fresh repeats on exactly one assigned physical GPU."""
import os
from pathlib import Path
from argparse import ArgumentParser
import json, time, traceback

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['0', '1']
import numpy as np
from locked_r10_session import LockedR10Session
from native_session import write_json, file_sha


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = ArgumentParser()
    ap.add_argument('--payload', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--worker', type=int, choices=[0, 1], required=True)
    args = ap.parse_args()
    payload = args.payload.resolve(); root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    protocol = read(payload / 'locked_R10_protocol.json')
    seeds = read(payload / 'seed_registration.json')
    partition = protocol['workers'][args.worker]
    assert partition['worker_id'] == args.worker
    assert str(partition['physical_gpu']) == os.environ['CUDA_VISIBLE_DEVICES']
    assert protocol['repeats_per_image'] == 10 and protocol['data_images'] == 540
    assert protocol['readers_tested'] == 1 and not protocol['reader_fit']
    entry = read(payload / 'candidates/manifest.json')['candidates'][0]
    assert entry['pool_sizes'] == [39, 44, 59]
    assert entry == protocol['candidate']
    try:
        session = LockedR10Session(payload / 'native_source', root, '3class')
        session.worker_id = args.worker
        session.visible_device = os.environ['CUDA_VISIBLE_DEVICES']
        session.expected_data_launches = 25
        session.registered_repeat_ids = partition['repeat_ids']
        session.original_cap = dict(session.cap)
        session.original_identity = dict(session.engine_identity)
        session.validation_fixed_parameters = protocol['parameters']
        session.validation_fixed_mu0 = protocol['mu0']
        session.install_input(entry, payload / 'candidates')
        session.prepare()
        session.install_input(entry, payload / 'candidates')
        dataset = session.run_dataset(candidate_id='locked142', parameters=protocol['parameters'],
            mu0=protocol['mu0'], image_ids=list(range(540)), repeat_ids=partition['repeat_ids'],
            seed_base=seeds['data_seed_base'], label='fresh_locked_R10')
        manifest = read(dataset / 'dataset_manifest.json')
        assert manifest['status'] == 'complete_verified' and len(manifest['batches']) == 25
        assert manifest['actual_native_ticks'] == 30000 and not manifest['prefix_optimization_enabled']
        assert manifest['repeat_ids'] == partition['repeat_ids']
        expected = [row['seed'] for row in seeds['launches'] if row['repeat'] in partition['repeat_ids']]
        assert [b['seed'] for b in manifest['batches']] == expected
        write_json(root / 'worker_result.json', dict(status='complete', worker_id=args.worker,
            physical_gpu_visible_device=session.visible_device, logical_gpu_id=0,
            repeat_ids=partition['repeat_ids'], images_per_repeat=540,
            data_trials=2700, data_launches=25, actual_native_ticks=30000,
            dataset=str(dataset.relative_to(root)), dataset_manifest_sha256=file_sha(dataset / 'dataset_manifest.json'),
            elapsed_s=time.monotonic()-started, technical_neural_launches=0))
        print('LOCKED_R10_WORKER_COMPLETE ' + json.dumps(dict(worker=args.worker, repeats=partition['repeat_ids'], data_trials=2700, batches=25)), flush=True)
    except BaseException as exc:
        write_json(root / 'worker_failure.json', dict(status='failed', error_type=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
