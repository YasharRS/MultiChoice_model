"""Reuse preserved, independently checked native CUDA evidence for an account."""
from pathlib import Path

from behavioral.pilot.common import read, sha


ACCOUNTS = {'yasharrs', 'yasharrshahir', 'yshahir', 'thisisyrs', 'aahm18766', 'ibrainbytes'}
CASES = {'default', 'mixed_ab', 'mixed_ba', 'excitation_only', 'membrane_only'}


def native_qualification(root, account, phase, proof_path):
    from tools.collect_kaggle_wang_results import Inventory
    from decision.extended_validation import source_hashes

    root, proof_path = Path(root).resolve(), Path(proof_path).resolve()
    proof = read(proof_path)
    if account not in ACCOUNTS or proof.get('status') != 'verified':
        raise ValueError('A verified native CUDA experiment for an authorized account is required')
    run = proof['run_id']
    if not run.startswith(phase + '-') or '/' in run or '\\' in run:
        raise ValueError('Qualification must belong to the retained scientific phase')
    work = root.parent / 'work/kaggle_parallel_vision' / run
    if not proof_path.is_relative_to(work.resolve()):
        raise ValueError('Qualification report is outside its preserved experiment')
    manifest_path = root / 'dist/kaggle_parallel_vision' / run / 'jobs_manifest.json'
    manifest = read(manifest_path)
    if sha(manifest_path) != proof['jobs_manifest_sha256']:
        raise ValueError('Qualification source manifest changed')
    jobs = [j for j in manifest['jobs'] if j['account'] == account]
    if len(jobs) != 1:
        raise ValueError('A unique native qualification for this account is required')
    job = jobs[0]
    saved = read(work / 'deployment.json')['jobs'][job['job']]
    reviews = [p for p in proof['jobs'] if p['ref'] == job['kernel_slug']]
    if len(reviews) != 1:
        raise ValueError('Qualification account and reviewed notebook disagree')
    review = reviews[0]
    if (saved.get('status') != 'COMPLETE' or review.get('status') != 'verified'
            or review.get('errors') != [] or review.get('version') != saved.get('version_number')
            or review.get('native_trials', 0) <= 0 or not job['kernel_slug'].startswith(account + '/')
            or saved.get('ref') != job['kernel_slug']):
        raise ValueError('Qualification is not a completed exact-version native execution')
    parity = review.get('independent_gpu_parity', {})
    if not CASES <= parity.keys() or any(not parity[c].get('passed') or parity[c].get('errors') for c in CASES):
        raise ValueError('Independent CPU-CUDA parity was not verified')
    inventory_path = work / 'artifact_inventory' / (job['job'] + '.json')
    if sha(inventory_path) != review['inventory_sha256']:
        raise ValueError('Qualification inventory changed after independent review')
    inv = Inventory(inventory_path, job, saved, work)
    gpu = inv.json('human_outputs/gpu_validation/report.json')
    if (not inv.value.get('backup_complete') or gpu.get('passed') is not True
            or gpu.get('full_neurons_per_replica') != 2000 or gpu.get('source_hashes') != source_hashes()
            or not CASES <= gpu.get('cases', {}).keys()
            or any(not gpu['cases'][c].get('passed') for c in CASES)):
        raise ValueError('Preserved full-Wang CUDA qualification is invalid or its equations changed')
    return dict(kind='verified_full_wang_cpu_cuda_parity', ref=job['kernel_slug'],
                version=saved['version_number'], report_sha256=sha(inv.get('human_outputs/gpu_validation/report.json')),
                independent_review=str(proof_path), independent_review_sha256=sha(proof_path))


def private_base(old, account, phase, root):
    """Reuse the account-owned base; never upload a copy or change its access."""
    journal = Path(root).parent / 'work/kaggle_parallel_vision' / (phase + '-new-accounts') / 'source_uploads' / f'source-{old["tasks"][0]}-{account}.json'
    if journal.exists():
        base = read(journal)
        if base.get('status') != 'ready_private_v1' or base.get('bundle_sha256') != old['bundle_sha256']:
            raise ValueError('Private source publication is not ready')
        base = dict(ref=base['ref'], is_private=base.get('is_private'), version=base.get('version'), sha256=base['bundle_sha256'])
    else:
        base = old.get('bundle_input') or {}
    if (not base.get('ref', '').startswith(account + '/') or base.get('is_private') is not True
            or base.get('version') != 1 or base.get('sha256') != old['bundle_sha256']):
        raise ValueError('An unchanged account-owned private v1 source is required')
    return base
