"""Read-only independent native-input preflight before private publication."""
from pathlib import Path
import argparse,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule,batch_input
from behavioral.research.human_bridge_plan import reconstruct_plan
from tools.collect_human_bridge_native import controlled_coupling_scope,parent_job
from tools.review_human_native_evidence import verify_evidence
from tools.upload_private_wang_bundles import validate
from decision.config import WangConfig


def check(jobs,output):
    jobs,output=Path(jobs),Path(output)
    if output.exists():raise FileExistsError('Preserve preflight attempts')
    manifest=read(jobs);job=manifest['jobs'][0]
    if len(manifest['jobs'])!=1:raise ValueError('One qualified transfer required')
    scope=controlled_coupling_scope(job);validate(job)
    parent=parent_job(job)
    with zipfile.ZipFile(job['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'))
        with zipfile.ZipFile(parent['bundle_path']) as old:
            previous=json.loads(old.read('source_manifest.json'))
        with zipfile.ZipFile(job['pilot_base_bundle_path']) as base:
            original=json.loads(base.read('source_manifest.json'))
        assert source['retained_runtime_sha256']==previous['files']
        assert all(source['files'][n]==d for n,d in previous['files'].items())
        for field,prefix in (('retained_neuronal_sha256',('decision/','validation_evidence/')),('retained_evidence_sha256',('evidence_inputs/',))):
            expected={n:d for n,d in original['files'].items() if n.startswith(prefix)}
            assert source[field]==expected
        assert source['human_supervision_used'] and not source['raw_human_records_included'] and not source['human_response_targets_included']
    capsule=HumanBridgeEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,
        job['evidence_origin_manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    reconstructed=verify_evidence(job,capsule);plan=reconstruct_plan(job,capsule)
    cfg=WangConfig(3,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
    maximum=0.
    for batch in plan['batches']:
        e,g,valid,_,schedule,_=batch_input(capsule,batch,cfg)
        maximum=max(maximum,float(e.max()*g));assert not schedule[:500].any() and not schedule[10500:].any()
        assert not e[[s for s in range(20) if s not in valid]].any()
        if batch['phase']=='baseline_anchor':
            with zfile(job['bundle_path'],'input_anchor/activity.npz') as a:
                np.testing.assert_array_equal(a['input_evidence'],e);np.testing.assert_array_equal(a['gain_hz'],g)
    result=dict(status='verified',jobs_manifest_sha256=sha(jobs),scope=scope,evidence_reconstruction=reconstructed,
        canonical_batches=len(plan['batches']),native_data_paths=2160,maximum_rate_hz=maximum,
        native_probability_bound=maximum*.0001,exact_old_anchor_input=True,unchanged_parent_source=True,
        new_human_fit=False,new_SNN_training=False,raw_human_records_or_targets_uploaded=False,
        actual_CUDA_verified=False,actual_CUDA_is_mandatory_worker_gate=True,source_sha256=sha(__file__))
    write(output,result);return result


def zfile(path,name):
    import io
    with zipfile.ZipFile(path) as z:return np.load(io.BytesIO(z.read(name)),allow_pickle=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.jobs,a.output);print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],exact_old_anchor_input=r['exact_old_anchor_input'])))
