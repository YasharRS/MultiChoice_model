"""Explicit private-source lookup plus independently reviewed evidence replay.

Private input bytes are never represented as published remote artifacts. Every
remote scientific artifact still passes the original exact-version Inventory.
"""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
from behavioral.pilot.common import read,sha
from tools.native_source_storage import verify_receipt
from tools.vision_artifacts import _io_path


ADDITIONS=('bridge/human_bridge_capsule.py','behavioral/research/human_bridge_plan.py',
           'behavioral/research/human_bridge_gpu.py','bridge/drive_time_capsule.py',
           'behavioral/research/drive_time_native_plan.py','behavioral/research/drive_time_native_gpu.py')


class PrivateSourceInventory:
    def __init__(self,remote,job,output):
        self.remote,self.path,self.value=remote,remote.path,remote.value
        self.job=job;self.bundle=Path(job['bundle_path'])
        if sha(self.bundle)!=job['bundle_sha256']:raise ValueError('Preserved private input source changed')
        with zipfile.ZipFile(self.bundle) as z:
            raw=z.read('source_manifest.json');self.source=json.loads(raw)
            if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('Source manifest changed')
            if len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(self.source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried input source')
            for name,digest in self.source['files'].items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError('Private input member changed')
        record=remote.json('runtime_source_receipt.json')
        self.proof=verify_receipt(record,job,self.source)
        metadata=remote.json('remote_job_manifest.json')
        if (metadata['source_manifest']!=self.source or metadata['source_publication_policy']!=job['source_publication_policy']
                or metadata['source_integrity']!=dict(passed=True,phase='worker_finished',receipt_sha256=sha(remote.get('runtime_source_receipt.json')))):
            raise ValueError('Runtime private source receipt is not bound to remote manifest')
        self.prefix='private_input_source/'+job['bundle_sha256'][:16]+'/'
        self.cache=(Path(output)/'private_source_cache'/job['bundle_sha256']).resolve()

    def get(self,name):
        if not name.startswith(self.prefix):return self.remote.get(name)
        relative=name[len(self.prefix):]
        if relative not in self.source['files']:raise ValueError('Unknown private input member')
        path=(self.cache/relative).resolve()
        if not path.is_relative_to(self.cache):raise ValueError('Unsafe private input member')
        io_path=_io_path(path)
        if not io_path.exists():
            io_path.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(self.bundle) as z,z.open(relative) as src,io_path.open('xb') as dst:
                import shutil
                shutil.copyfileobj(src,dst,1024*1024)
        if sha(io_path)!=self.source['files'][relative]:raise ValueError('Private source cache changed')
        return io_path

    def json(self,name):return read(self.get(name))

    def bound(self,name,spec):
        if name.startswith(self.prefix):raise ValueError('Private inputs are not remotely bound output artifacts')
        return self.remote.bound(name,spec)


def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    from tools.confidence_transfer_common import require
    original_jobs=read(job['reference_R10_jobs'])
    parent=next(j for j in original_jobs['jobs'] if j['tasks']==job['tasks'] and j['native_plan']['coverage']['shard_index']==0)
    original=sensory_reconstruction(parent,capsule.base)
    registration=job['human_bridge_design'];require(registration['TRAIN_review'])
    review=read(registration['TRAIN_review']['path']);require(review['fit_plan'])
    if review['status']!='verified' or not review['all80_last_iterates_checked']:raise ValueError('Independent complete TRAIN review required')
    plan=read(review['fit_plan']['path']);require(plan['inputs']);inputs=read(plan['inputs']['path'])
    task=job['tasks'][0];require(inputs['tasks'][task]);features=read(inputs['tasks'][task]['path'])['features']
    require(features['phi']);x=np.load(features['phi']['path'],mmap_mode='r',allow_pickle=False)
    checked=[]
    for name,c in capsule.human_contexts.items():
        record=next(r for r in review['records'] if r['task']==task and r['context']==c['context'] and r['family']==c['objective_family'])
        if not record['native_probe_eligible']:raise ValueError('Unqualified human-TRAIN head entered native probe')
        require(record['result']);fitted=read(record['result']['path']);require(fitted['model'])
        with np.load(fitted['model']['path'],allow_pickle=False) as z:w=z['weights'].copy()
        np.testing.assert_array_equal(w,np.load(capsule.bound(c['head_path'],c['mapping_sha256']),allow_pickle=False))
        e=np.maximum(x.reshape(-1,256)@w,0).reshape(len(x),30,len(capsule.classes))
        np.testing.assert_allclose(capsule.arrays[name]['test_noisy'],e,rtol=0,atol=1e-10)
        if c['positive_scale95']!=features['baseline_scale95'] or capsule.gain_hz(name,40)!=40*40/features['baseline_scale95']:
            raise ValueError('Frozen original visual TRAIN scale changed')
        checked.append(name)
    if set(checked)!=set(registration['eligible_cases'][task]):raise ValueError('Only the declared qualified bank may transport')
    return dict(status='verified',original_visual_evidence=original,contexts=checked,
                actual_evidence_recomputed=True,held_human_target_files_read=False,
                static_original_visual_scale95=features['baseline_scale95'],
                human_supervision_used=True,diagnostic_probabilities_used_as_input=False)
