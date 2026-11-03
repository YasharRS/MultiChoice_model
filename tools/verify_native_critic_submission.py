"""Audit the two explicit source_0 full-Wang pilots on the official server."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import (
    account_client, get_existing, prepare_job, notebook_fingerprint,
    normalize_kernel_ref, write_json,
)
from tools.vision_artifacts import sha256_file


def stage_jobs(manifest):
    jobs = manifest['jobs']
    if (len(jobs) != 2 or {tuple(j['tasks']) for j in jobs} != {('3class',), ('4class',)}
            or not all(j.get('current_native_critic_Wang_GP_v29') is True
                       and j.get('current_Wang_BO_initial_v29') is False
                       and j.get('current_Wang_BO_adaptive_v29') is False
                       and j.get('native_execution') == 'two_gpu_native_Wang_critic_guided_GP_v29'
                       and j.get('human_supervised_connector') is False
                       and j.get('human_data_uploaded') is False for j in jobs)
            or sum(j['native_plan']['coverage']['native_data_paths'] for j in jobs) != 915):
        raise ValueError('Exactly two registered, visual-W0 source_0 pilots required')
    for job in jobs:
        owners = job['native_plan']['coverage']['candidate_owners']
        if (len(owners) != 1 or any(len(v) != 1 or v[0]['context'] != 'source_0'
                                    for v in owners.values())):
            raise ValueError('Foreign or additional adaptive context')
    return jobs


def verify(jobs, state, output):
    jobs, state, output = (Path(p).resolve() for p in (jobs, state, output))
    if output.exists():
        raise FileExistsError('Preserve every exact-version audit')
    manifest = json.loads(jobs.read_text())
    deployment = json.loads(state.read_text())
    if deployment['run_id'] != manifest['run_id']:
        raise ValueError('Deployment identity differs')
    results = []
    for job in stage_jobs(manifest):
        saved = deployment['jobs'][job['job']]
        _, _, fingerprint = prepare_job(job)
        if saved['version_number'] != 1 or saved['ref'] != job['kernel_slug']:
            raise ValueError('Exact v1 submission state required')
        with account_client(job) as client:
            existing = get_existing(client, job)
        if existing is None:
            raise ValueError('Reconcile invisible or ambiguous submission; never duplicate')
        m = existing.metadata
        actual = notebook_fingerprint(existing.blob.source)
        if (not m.is_private or not m.enable_gpu or m.machine_shape != 'NvidiaTeslaT4'
                or m.current_version_number != 1
                or normalize_kernel_ref(m.ref, job['kernel_slug']) != job['kernel_slug']
                or actual != fingerprint or saved['source_fingerprint'] != fingerprint):
            raise ValueError('Official source/version/privacy/GPU request differs')
        results.append(dict(ref=job['kernel_slug'], version=1, is_private=True,
                            enable_gpu=True, machine_shape=m.machine_shape,
                            source_fingerprint=actual, runtime_GPU_access_verified=False))
    result = dict(status='verified', checked_at=datetime.now(timezone.utc).isoformat(),
                  jobs_manifest_sha256=sha256_file(jobs), deployment_sha256=sha256_file(state),
                  jobs=results, server_audit_source_sha256=sha256_file(__file__),
                  actual_CUDA_still_requires_worker_gates=True,
                  human_fit_accepted=False, goal_complete=False)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.jobs, args.state, args.output)
    print(json.dumps(dict(status=result['status'], jobs=result['jobs'])))
