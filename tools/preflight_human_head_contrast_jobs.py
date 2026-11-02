"""Independently replay every prepared K3 input and private source inventory."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,io,json,sys,zipfile,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.human_head_contrast_capsule import batch_input
from behavioral.research.human_head_contrast_plan import reconstruct_plan,DATA_PHASE,CONDITIONS
from behavioral.research.human_head_contrast_validation import evidence as independent_evidence
from tools.review_human_native_evidence import verify_evidence
from tools.collect_human_head_contrast import controlled_coupling_scope,parent_job
from tools.upload_private_wang_bundles import validate
from decision.config import WangConfig


def check(jobs,output):
    jobs,output=map(lambda p:Path(p).resolve(),(jobs,output))
    if output.exists():raise FileExistsError('Preserve every independent preflight')
    manifest=read(jobs);assert len(manifest['jobs'])==3
    seen=set();conditions=set();entries=[];capsule=None;reconstruction=None;source_hash=None
    for job in manifest['jobs']:
        scope=controlled_coupling_scope(job);parent=parent_job(job)
        patch_job=dict(job,bundle_path=job['private_patch_path'],bundle_sha256=job['private_patch_input']['sha256'],bundle_input=job['private_patch_input'])
        validate(patch_job)
        assert sha(job['bundle_path'])==job['bundle_sha256']
        with zipfile.ZipFile(job['bundle_path']) as z,zipfile.ZipFile(parent['bundle_path']) as old,zipfile.ZipFile(job['pilot_base_bundle_path']) as base:
            source=json.loads(z.read('source_manifest.json'));previous=json.loads(old.read('source_manifest.json'));original=json.loads(base.read('source_manifest.json'))
            assert set(z.namelist())==set(source['files'])|{'source_manifest.json'}
            for n,d in source['files'].items():
                with z.open(n) as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==d
            assert source['retained_runtime_sha256']==previous['files']
            assert all(source['files'][n]==d for n,d in previous['files'].items())
            for field,prefixes in (('retained_neuronal_sha256',('decision/','validation_evidence/')),('retained_evidence_sha256',('evidence_inputs/',))):
                expected={n:d for n,d in original['files'].items() if n.startswith(prefixes)}
                assert source[field]==expected
            assert source['human_supervision_used'] and not source['raw_human_records_included'] and not source['human_response_targets_included']
            if source_hash is None:source_hash=job['bundle_sha256']
            assert source_hash==job['bundle_sha256']
            with np.load(io.BytesIO(z.read('input_anchor/activity.npz')),allow_pickle=False) as a:anchor={k:a[k] for k in ('input_evidence','gain_hz')}
        if capsule is None:
            capsule=HumanBridgeEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
            reconstruction=verify_evidence(job,capsule)
        plan=reconstruct_plan(job,capsule);cfg=WangConfig(3,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        maximum=0.;npaths=0
        for batch in plan['batches']:
            e,g,valid,_,schedule,audit=batch_input(capsule,batch,cfg);maximum=max(maximum,float(e.max()*g))
            assert np.isfinite(e).all() and e.min()>=0 and not schedule[:500].any() and not schedule[10500:].any()
            assert not e[[s for s in range(20) if s not in valid]].any() and not audit['image_normalization']
            if batch['phase']=='baseline_anchor':
                np.testing.assert_array_equal(e,anchor['input_evidence']);np.testing.assert_array_equal(g,anchor['gain_hz'])
            if batch['phase']!=DATA_PHASE:continue
            head=batch['setting']['evidence_case'];c=batch['setting']['input_compression']['contrast_fraction'];conditions.add((head,c))
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=head,c,item['index'];assert key not in seen;seen.add(key);npaths+=1
                assert slot==item['expected_slot'] and item['repeat']==0
                original=capsule.evidence(head,item)
                expected=independent_evidence(original,batch['setting']['input_compression'],item,'3class',capsule.classes)
                np.testing.assert_allclose(e[slot],expected,atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(e[slot].sum(-1),original.sum(-1),atol=1e-12,rtol=1e-12)
        assert npaths==plan['coverage']['native_data_paths'] and maximum*.0001<=1
        entries.append(dict(job=job['job'],account=job['account'],canonical_batches=len(plan['batches']),native_data_paths=npaths,maximum_rate_hz=maximum,scope=scope))
    assert len(seen)==4320 and conditions=={(c['head'],c['contrast']) for c in CONDITIONS}
    result=dict(status='verified',jobs_manifest_sha256=sha(jobs),jobs=entries,native_data_paths=len(seen),source_sha256=source_hash,evidence_reconstruction=reconstruction,
        duplicate_head_condition_images=0,per_bin_total_drive_preserved=True,old_anchor_byte_exact=True,zero_and_causality_input_audit=read(ROOT/'research/HUMAN_HEAD_CONTRAST_PREPARATION_20261102.json')['input_preflight'],
        raw_humans_or_targets_uploaded=False,new_SNN_training=False,actual_CUDA_verified=False,actual_CUDA_mandatory_worker_gate=True,human_fit_accepted=False,goal_complete=False,preflight_source_sha256=sha(__file__))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=check(a.jobs,a.output)
    print(json.dumps({k:r[k] for k in ('status','native_data_paths','duplicate_head_condition_images')}))
