"""One pinned142 input, one reader, two GPUs, exactly fifty fresh data launches."""
from pathlib import Path
from argparse import ArgumentParser
import json, os, shutil, subprocess, sys, time, traceback
from native_session import write_json, file_sha, identity_sha
from locked_r10_analysis import assess


def read(path):
    return json.loads(Path(path).read_text())


def progress(root, workers, protocol):
    states = []; total = 0; trials = 0
    for part in protocol['workers']:
        path = root/'native'/('worker_'+str(part['worker_id']))/'fresh_locked_R10/locked142/dataset_manifest.json'
        if path.is_file():
            m = read(path); count = len(m['batches']); data = sum(b['data_images'] for b in m['batches'])
        else:
            count = data = 0
        total += count; trials += data
        states.append(dict(worker=part['worker_id'], completed_batches=count, total_batches=25, completed_image_trials=data))
    value = dict(phase='native', completed_batches=total, total_batches=50,
                 completed_image_trials=trials, total_image_trials=5400, workers=states)
    write_json(root/'progress.json', value)
    print('LOCKED_R10_PROGRESS '+json.dumps(value), flush=True)


def combine(root, protocol):
    target = root/'native/combined_R10/locked142'; target.mkdir(parents=True, exist_ok=True)
    worker_manifests = []; batches = []; seen = set(); seeds = set()
    first = None
    for part in protocol['workers']:
        wid = part['worker_id']; base = root/'native'/('worker_'+str(wid))
        result = read(base/'worker_result.json'); assert result['status'] == 'complete'
        folder = base/result['dataset']; path = folder/'dataset_manifest.json'; m = read(path)
        assert file_sha(path) == result['dataset_manifest_sha256']
        assert m['status'] == 'complete_verified' and m['repeat_ids'] == part['repeat_ids']
        assert len(m['batches']) == 25 and m['actual_native_ticks'] == 30000
        if first is None:
            first = m
        else:
            for key in ['engine_identity', 'config', 'parameters', 'mu0', 'image_indices', 'source_members_sha256']:
                assert m[key] == first[key], 'Workers differ: '+key
        worker_manifests.append(dict(worker_id=wid, relative_path=str(path.relative_to(root)),
            sha256=file_sha(path), worker_dataset_identity_sha256=m['dataset_identity_sha256'],
            repeat_ids=m['repeat_ids'], physical_gpu=part['physical_gpu']))
        for batch in m['batches']:
            key = (batch['repeat'], batch['batch'])
            assert key not in seen and batch['seed'] not in seeds
            seen.add(key); seeds.add(batch['seed'])
            src = folder/(batch['name']+'.npz'); dst = target/src.name
            assert file_sha(src) == batch['raw_sha256']
            if dst.exists():
                assert file_sha(dst) == batch['raw_sha256']
            else:
                os.link(src, dst)
            batches.append(dict(batch, worker_id=wid,
                worker_dataset_identity_sha256=m['dataset_identity_sha256'],
                worker_manifest_sha256=file_sha(path), original_relative_raw_path=str(src.relative_to(root))))
    assert seen == {(r,b) for r in range(10) for b in range(5)}
    assert len(seeds) == 50 and sum(b['data_images'] for b in batches) == 5400
    m = dict(first)
    m.update(schema='locked_R10_two_worker_combined_native_dataset_v1', status='complete_verified',
        label='fresh_locked_R10_combined', repeat_ids=list(range(10)), actual_repeats_per_image=10,
        actual_native_executable_runs=len(batches),
        batches=sorted(batches, key=lambda b:(b['repeat'],b['batch'])), worker_datasets=worker_manifests,
        dataset_identity_sha256=identity_sha(dict(worker_datasets=worker_manifests,
            locked_protocol_sha256=file_sha(root/'locked_R10_protocol.json'))),
        combined_manifest_identity_note='Raw identities remain pinned to original worker manifests; combination uses hardlinks, never rewrites raw data.',
        all_registered_images_covered=True, actual_native_ticks=30000, actual_native_duration_ms=3000.,
        prefix_optimization_enabled=False, final_fit_accepted=False)
    write_json(target/'dataset_manifest.json', m)
    return target


def main():
    ap = ArgumentParser(); ap.add_argument('--payload',type=Path,required=True); ap.add_argument('--root',type=Path,required=True)
    args = ap.parse_args(); payload=args.payload.resolve(); root=args.root.resolve()
    started=time.monotonic(); root.mkdir(parents=True,exist_ok=True)
    protocol=read(payload/'locked_R10_protocol.json'); seeds=read(payload/'seed_registration.json')
    assert protocol['repeats_per_image']==10 and protocol['readers_tested']==1
    assert sorted(r for w in protocol['workers'] for r in w['repeat_ids'])==list(range(10))
    for name in ['locked_R10_protocol.json','seed_registration.json','locked_profile.json']:
        shutil.copy2(payload/name,root/name)
    workers=[]; streams=[]
    try:
        for part in protocol['workers']:
            wid=part['worker_id']; worker_root=root/'native'/('worker_'+str(wid))
            worker_root.mkdir(parents=True,exist_ok=True)
            log=(root/('worker_'+str(wid)+'.log')).open('w');streams.append(log)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(part['physical_gpu']),PYTHONUNBUFFERED='1',
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            command=[sys.executable,'-u',str(payload/'code/locked_r10_worker.py'),
                '--payload',str(payload),'--root',str(worker_root),'--worker',str(wid)]
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            workers.append(process)
        last=0
        while any(p.poll() is None for p in workers):
            for wid,p in enumerate(workers):
                if p.poll() not in [None,0]:
                    raise RuntimeError('Frozen R10 worker '+str(wid)+' failed with exit '+str(p.returncode))
            if time.monotonic()-last>=25:
                progress(root,workers,protocol);last=time.monotonic()
            time.sleep(2)
        assert all(p.returncode==0 for p in workers)
        progress(root,workers,protocol)
        dataset=combine(root,protocol)
        summary=assess(dataset,payload/'reference',root/'analysis',protocol)
        write_json(root/'result.json',dict(status='complete',mode='prelocked142_fresh_actual_R10',
            dataset=str(dataset.relative_to(root)), analysis='analysis', data_images=540,
            repeats_per_image=10, native_data_trials=5400, native_data_launches=50,
            technical_neural_launches=0, source_memberships=[39,44,59],
            frozen_reader=protocol['reader'], no_new_fit_or_selection=True,
            no_historical_repeats_included=True, summary=summary,
            elapsed_s=time.monotonic()-started))
        write_json(root/'progress.json',dict(phase='complete',completed_batches=50,total_batches=50,
            completed_image_trials=5400,total_image_trials=5400))
        print('LOCKED_R10_COMPLETE '+json.dumps(dict(images=540,repeats=10,batches=50,
            native_trials=5400,readers=1,elapsed_s=time.monotonic()-started)),flush=True)
    except BaseException as exc:
        write_json(root/'failure.json',dict(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
        raise
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:
            if p.poll() is None:
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill()
        for stream in streams:stream.close()


if __name__=='__main__':
    main()
