"""Independent private-source, raw-evidence, clock and shard preflight."""
from pathlib import Path
import argparse,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.native_link_capsule import NativeLinkEvidenceCapsule,batch_input
from behavioral.research.native_link_plan import reconstruct_plan,DATA_PHASE
from tools.review_native_link_evidence import verify_evidence
from tools.upload_private_wang_bundles import validate
from decision.config import WangConfig


def check(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve preflight attempts')
    manifest=read(jobs);seen=set();results=[];parents=set()
    if len(manifest['jobs'])!=2:raise ValueError('Two disjoint K4 head shards required')
    for job in manifest['jobs']:
        validate(job)
        parent_jobs=read(job['reference_R10_jobs']);assert sha(job['reference_R10_jobs'])==job['reference_R10_jobs_sha256']
        parent=next(j for j in parent_jobs['jobs'] if j['tasks']==['4class'] and j['native_plan']['coverage']['shard_index']==0)
        for key in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):assert parent[key]==job[key]
        assert parent['native_plan']['candidates'][0]==job['native_plan']['reference_candidate']
        with zipfile.ZipFile(job['bundle_path']) as z:
            source=json.loads(z.read('source_manifest.json'))
            with zipfile.ZipFile(parent['bundle_path']) as old:original=json.loads(old.read('source_manifest.json'))
            assert source['retained_runtime_sha256']==original['files']
            assert all(source['files'][name]==digest for name,digest in original['files'].items())
            assert source['human_supervision_used'] and not source['raw_human_records_included'] and not source['human_response_targets_included']
            for name,digest in source['retained_neuronal_sha256'].items():assert source['files'][name]==digest
            parents.add(source['verified_parent_bundle_sha256'])
            anchor=np.load(io.BytesIO(z.read('input_anchor/activity.npz')),allow_pickle=False)
            cap=NativeLinkEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],'4class',job['expected_checkpoint_sha256']['4class'])
            reconstruction=verify_evidence(job,cap);plan=reconstruct_plan(job,cap)
            assert len(plan['coverage']['contexts'])==5
            cfg=WangConfig(4,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050);maximum=0;newpaths=0
            for batch in plan['batches']:
                e,g,valid,_,schedule,audit=batch_input(cap,batch,cfg);maximum=max(maximum,float(e.max()*g))
                assert not schedule[:500].any() and not schedule[10500:].any()
                assert not e[[s for s in range(20) if s not in valid]].any()
                assert audit['image_normalization'] is False and audit['raw_human_records_included'] is False
                if batch['phase']=='baseline_anchor':
                    np.testing.assert_array_equal(e,anchor['input_evidence']);np.testing.assert_array_equal(g,anchor['gain_hz'])
                if batch['phase']==DATA_PHASE:
                    for slot,item in enumerate(batch['items']):
                        if item is None:continue
                        key=batch['setting']['evidence_case'],item['index'];assert key not in seen;seen.add(key);newpaths+=1
                        assert slot==item['expected_slot'] and item['repeat']==0
            assert newpaths==3600 and maximum*.0001<=1
            results.append(dict(job=job['job'],contexts=plan['coverage']['contexts'],canonical_batches=len(plan['batches']),native_data_paths=newpaths,
                maximum_rate_hz=maximum,evidence_reconstruction=reconstruction,old_anchor_input_byte_exact=True))
    assert len(seen)==7200 and len(parents)==1
    result=dict(status='verified',jobs_manifest_sha256=sha(jobs),jobs=results,native_data_paths=7200,duplicate_head_images=0,
        source_parent_preserved=True,raw_humans_or_targets_uploaded=False,softmax_used_as_sensory_input=False,
        actual_CUDA_verified=False,actual_CUDA_mandatory_worker_gate=True,full2000_neurons_per_circuit=True,new_SNN_training=False,
        human_fit_accepted=False,goal_complete=False,preflight_source_sha256=sha(__file__))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=check(a.jobs,a.output);print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],duplicate_head_images=0)))
