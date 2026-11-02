"""Check all new K3 contrast schedules without fitting or simulating Wang."""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule,batch_input as original_input
from bridge.human_head_contrast_capsule import batch_input
from behavioral.research.human_bridge_plan import reconstruct_plan
from decision.config import WangConfig
from tools.kaggle_parallel_vision import write_json


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def preflight(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every contrast schedule audit')
    tick=time.monotonic();cpu=time.process_time();regpath=ROOT/'research/HUMAN_BRIDGE_NATIVE_CONTRAST_CONTROL_20261102.json';reg=read(regpath)
    jobs=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-human-bridge-20261102t094400z/jobs_manifest.json';job=read(jobs)['jobs'][0]
    cap=HumanBridgeEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    if list(cap.human_contexts)!=reg['contexts'] or reg['intervention']['new_contrasts']!=[.5,.25]:raise ValueError('Registered new human-head contrast scope differs')
    for name,digest in reg['head_identity_sha256'].items():
        if cap.cases[name]['mapping_sha256']!=digest:raise ValueError('A new human-head identity changed')
    plan=reconstruct_plan(job,cap);cfg=WangConfig(3,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
    cases=[];seen=set();max_rate=0.;largest_error=0.
    for original in plan['batches'][3:]:
        e0,g,valid,parameters,s0,_=original_input(cap,original,cfg)
        for contrast in (.5,.25):
            batch=copy.deepcopy(original);batch['setting']['input_compression']=dict(gain_fraction=1.,contrast_fraction=contrast)
            e,g1,slots,p,s,audit=batch_input(cap,batch,cfg)
            expected=e0.mean(-1,keepdims=True)+contrast*(e0-e0.mean(-1,keepdims=True))
            np.testing.assert_allclose(e,expected,atol=1e-12,rtol=1e-12)
            assert g1==g and slots==valid and p==parameters
            np.testing.assert_allclose(e.sum(-1),e0.sum(-1),atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(s.sum(-1),s0.sum(-1),atol=1e-9,rtol=1e-12)
            largest_error=max(largest_error,float(np.abs(s.sum(-1)-s0.sum(-1)).max()))
            assert not s[:500].any() and not s[10500:].any() and not e[[i for i in range(20) if i not in valid]].any()
            assert not audit['image_normalization'] and e.min()>=0 and np.isfinite(e).all()
            max_rate=max(max_rate,float(e.max()*g));assert e.max()*g*.0001<=1.
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=batch['setting']['evidence_case'],contrast,item['index'];assert key not in seen;seen.add(key)
                assert item['expected_slot']==slot and item['repeat']==0
            cases.append(dict(head=batch['setting']['evidence_case'],contrast=contrast,old_batch_index=batch['index'],
                paths=len(valid),scale95=cap.cases[batch['setting']['evidence_case']]['positive_scale95'],
                evidence_sha256=hashlib.sha256(e.tobytes()).hexdigest(),schedule_sha256=hashlib.sha256(s.tobytes()).hexdigest()))
    assert len(seen)==4320 and len(cases)==216
    first=copy.deepcopy(plan['batches'][3]);first['setting']['input_compression']=dict(gain_fraction=1.,contrast_fraction=.5)
    class Altered:
        cases=cap.cases
        task=cap.task
        classes=cap.classes
        human_contexts=cap.human_contexts
        def gain_hz(self,name,multiplier):return cap.gain_hz(name,multiplier)
        def evidence(self,name,item):
            e=cap.evidence(name,item)
            if self.zero:e[:]=0
            else:e[15:]*=1.5
            return e
    proxy=Altered();proxy.zero=True;zero=batch_input(proxy,first,cfg);assert not zero[0].any() and not zero[4].any()
    proxy.zero=False;before=batch_input(cap,first,cfg);after=batch_input(proxy,first,cfg)
    np.testing.assert_array_equal(before[0][:,:15],after[0][:,:15]);np.testing.assert_array_equal(before[4][:5500],after[4][:5500])
    result=dict(schema='new_human_head_K3_contrast_schedule_preflight_v1',status='verified',registration=binding(regpath),source_job_manifest=binding(jobs),
        capsule_manifest=binding(job['evidence_origin_manifest']),cases=cases,planned_native_paths=4320,schedules_checked=216,
        maximum_rate_hz=max_rate,maximum_step_probability=max_rate*.0001,maximum_total_drive_roundoff_hz=largest_error,
        per_bin_total_drive_preserved=True,same_head_cleanTRAIN95=True,zero_input_zero=True,future_bins_do_not_change_past=True,
        physical_reference_R1_slots_preserved=True,model_weights_changed=False,raw_human_outcomes_read=False,
        new_native_paths=0,new_observer_fits=0,new_submissions=0,actual_CUDA_verified=False,full_native_source_preflight_still_required=True,
        wall_seconds=time.monotonic()-tick,process_seconds=time.process_time()-cpu,preflight_source_sha256=sha(__file__),human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=preflight(a.output)
    print(json.dumps({k:r[k] for k in ('status','planned_native_paths','schedules_checked','maximum_step_probability','new_submissions')}))
