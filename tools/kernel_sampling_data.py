"""Kernel-capable native subset validation; original fitter remains immutable."""
from pathlib import Path
from behavioral.pilot.common import read,sha,fingerprint
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.repeated_scope import merge_coverage
from bridge.kernel_capsule import KernelEvidenceCapsule as EvidenceCapsule
ROOT=Path(__file__).resolve().parents[1]

def checked_subset(path,task):
    path=Path(path);proof=read(path)
    if proof['schema']!='robust_wang_subset_repeated_bank_v1' or proof['status']!='verified':
        raise ValueError('A complete independently verified repeated subset is required')
    entries=[];rows=[];capsule=None
    for source in proof['inputs']:
        if source['version']!=1 or sha(source['proof'])!=source['sha256']:raise ValueError('Actual subset shard proof changed')
        raw=read(source['proof'])
        if raw.get('schema')!='kernel_R10_verified_bank_v1':raise ValueError('Kernel raw-spike verification required')
        run=raw['run_id'];jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
        if raw['status']!='verified' or raw['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Subset submitted manifest changed')
        entry=next(e for e in raw['jobs'] if e['task']==task)
        job=next(j for j in read(jobs)['jobs'] if j['kernel_slug']==source['ref'])
        inventory=ROOT.parent/'work/kaggle_parallel_vision'/run/'artifact_inventory'/(job['job']+'.json')
        if (entry['status']!='verified' or entry['ref']!=source['ref'] or entry['version']!=1
                or entry['evaluation_lock_sha256']!=proof['evaluation_lock_sha256']
                or sha(inventory)!=entry['inventory_sha256'] or sha(job['bundle_path'])!=entry['source_bundle_sha256']
                or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
            raise ValueError('Actual subset source, inventory, model lock or endpoint bytes changed')
        if job.get('native_execution') and entry.get('parallel_native_verification',{}).get('status')!='verified':
            raise ValueError('Actual-image parallel replay has not been independently verified')
        origin=Path(job['evidence_origin_manifest'])
        if sha(origin)!=job['evidence_origin_manifest_sha256'] or entry['sensory_reconstruction']['local_bank_manifest_sha256']!=sha(origin):
            raise ValueError('Frozen sensory evidence changed')
        current=EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
        if capsule is not None and capsule.manifest!=current.manifest:raise ValueError('Subset shards use different sensory capsules')
        capsule=current;entries.append(entry);rows.extend(read_endpoints(entry['endpoint_path']))
    if not entries:raise ValueError('No actual native shards')
    merged=merge_coverage(entries,rows,capsule);entry=next(e for e in proof['jobs'] if e['task']==task)
    if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Merged subset endpoints changed')
    actual=read_endpoints(entry['endpoint_path'])
    if (merged['coverage']!=entry['subset_repeated_coverage'] or len(actual)!=len(merged['data'])
            or {fingerprint(r) for r in actual}!={fingerprint(r) for r in merged['data']}):
        raise ValueError('Subset merge differs from its independently verified native shards')
    return proof,entry,actual

