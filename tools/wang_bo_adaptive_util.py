"""Current verified account-owned sources and measured runtime quote."""
from pathlib import Path
from copy import deepcopy
from behavioral.pilot.common import read,sha
ROOT=Path(__file__).resolve().parents[1]
INITIAL='20261031t201300z-wang-bo-init-20261103t005211z'
def previous(spec):
    jobs=read(ROOT/'dist/kaggle_parallel_vision'/INITIAL/'jobs_manifest.json')['jobs']
    return next(j for j in jobs if j['account']==spec['account'] and j['profile']==spec['profile'] and j['tasks']==[spec['task']])
def owned_base_spec(spec,private):
    j=previous(spec);source=deepcopy(j['bundle_input'])
    if source['sha256']!=sha(private) or source['ref'].split('/')[0]!=spec['account'] or not source['is_private']:raise ValueError('Same verified account-owned private base required')
    return source,False
def quote_required_seconds(spec):
    j=previous(spec);inv=read(ROOT.parent/'work/kaggle_parallel_vision'/INITIAL/'artifact_inventory'/(j['job']+'.json'))
    f=next(f for f in inv['files'] if f['name']=='human_outputs/report.json')
    if sha(f['local_path'])!=f['sha256']:raise ValueError('Measured current native timing changed')
    return read(f['local_path'])['wall_seconds']*max(1.,spec['canonical_batches']/len(j['native_plan']['batches']))+300.
