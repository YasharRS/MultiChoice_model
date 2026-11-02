"""Dataset-only patch descriptors usable by the stdlib/API interpreter."""
from copy import deepcopy
from behavioral.pilot.common import sha


def source_patch_job(job):
    """A dataset artifact descriptor, not a changed notebook/input identity."""
    spec=deepcopy(job['private_patch_input'])
    if (spec['ref'].split('/')[0]!=job['account'] or spec['is_private'] is not True
            or spec['version']!=1 or sha(job['private_patch_path'])!=spec['sha256']):
        raise ValueError('Exact own-account private patch required')
    return dict(job='source-patch-'+job['job'],account=job['account'],profile=job['profile'],
                artifact_role='private_code_and_frozen_human_head_patch',
                bundle_path=job['private_patch_path'],bundle_sha256=spec['sha256'],bundle_input=spec)
