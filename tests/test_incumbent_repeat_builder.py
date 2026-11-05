from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,zipfile
import pytest
from tools import build_incumbent_repeat_jobs as builder


def test_forecast_uses_uncompressed_two_copies_outputs_live_reserve_and_save():
    n=21_000_000
    expected=2*n+2*43*4*1024**2+645922816+8*1024**2+512*1024**2
    full=builder.forecast(n,expected,builder.LIVE_PRECISION_OUTPUT_BYTES)
    assert full['required_bytes']==expected and full['fits'] and not full['compression_ratio_assumed']
    no=builder.forecast(n,expected-1,builder.LIVE_PRECISION_OUTPUT_BYTES)
    assert not no['fits'] and no['deficit_bytes']==1
    done=builder.forecast(n,expected-645922816,0)
    assert done['fits'] and full['required_bytes']-done['required_bytes']==645922816


def proof_fixture(monkeypatch):
    jobs=[dict(job='j'+str(i),kernel_slug='owner/j'+str(i),incumbent_precision_v34=True) for i in range(4)]
    manifest=dict(run_id='live',jobs=jobs);state=dict(run_id='live',jobs={j['job']:dict(status='COMPLETE',ref=j['kernel_slug'],version_number=1) for j in jobs})
    m=dict(path='manifest',sha256='m');b=dict(path='bank',sha256='b')
    bank=dict(status='verified',jobs_manifest=m);controller=dict(status='native_bank_verified',verified_bank=b)
    inv={j['job']:dict(backup_complete=True,ref=j['kernel_slug'],version_number=1,files=[dict(backup_status='verified')]) for j in jobs}
    spec=dict(jobs_manifest=m,state_path='live/deployment.json',controller_path='controller')
    monkeypatch.setattr(builder,'bound',lambda x:manifest if x==m else bank)
    def read(path):
        path=str(path)
        if path==spec['state_path']:return state
        if path=='controller':return controller
        return inv[Path(path).stem]
    monkeypatch.setattr(builder,'read',read)
    return spec,state,controller,bank,inv


def test_live_or_unpreserved_wave_keeps_its_entire_output_reservation(monkeypatch):
    spec,state,controller,bank,inv=proof_fixture(monkeypatch)
    assert builder.remaining_precision_reservation(spec)==0
    controller['status']='native_running'
    assert builder.remaining_precision_reservation(spec)==645922816
    controller['status']='native_bank_verified';inv['j2']['backup_complete']=False
    assert builder.remaining_precision_reservation(spec)==645922816
    inv['j2']['backup_complete']=True;state['jobs']['j1']['version_number']=2
    assert builder.remaining_precision_reservation(spec)==645922816


def test_wrong_verified_bank_cannot_release_reserved_outputs(monkeypatch):
    spec,state,controller,bank,inv=proof_fixture(monkeypatch)
    bank['jobs_manifest']={'path':'another','sha256':'wrong'}
    assert builder.remaining_precision_reservation(spec)==645922816


def test_unsafe_check_only_and_materialization_leave_no_capsule_or_run(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();work=tmp_path/'work';work.mkdir()
    bundle=tmp_path/'parent.zip';payload=b'x';h=hashlib.sha256(payload).hexdigest()
    sm=dict(files={'x.py':h},contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
        human_response_targets_included=False,raw_human_records_included=False)
    with zipfile.ZipFile(bundle,'x') as z:z.writestr('x.py',payload);z.writestr('source_manifest.json',json.dumps(sm))
    anchor=tmp_path/'anchor.npz';anchor.write_bytes(b'fixture')
    parent=dict(bundle_path=str(bundle),bundle_sha256=builder.bind(bundle)['sha256'])
    reg=dict(schema='goal34_registered_K4_t5_repeat_confirmation',task='4class',context='source_0',repeats=[1,2],
        accounts={'1':'yasharrshahir','2':'yshahir'},observer_fitting=False,held_human_outcomes_used=False,
        source_sha256={},prior_costs=['past'],live_precision_reservation={})
    q={a:dict(status='available',profile='personal' if a=='yasharrshahir' else a,
        checked_at=datetime.now(timezone.utc).isoformat(),remaining_hours=4.) for a in reg['accounts'].values()}
    monkeypatch.setattr(builder,'ROOT',root);monkeypatch.setattr(builder,'WORK',work)
    monkeypatch.setattr(builder,'verify',lambda p:None);monkeypatch.setattr(builder,'REQUIRED_SOURCES',())
    monkeypatch.setattr(builder,'SOURCE_CONTRACT',());monkeypatch.setattr(builder,'bound',lambda p:{})
    monkeypatch.setattr(builder,'read',lambda p:reg if p=='reg' else q)
    monkeypatch.setattr(builder,'checked_parent',lambda r:(parent,{}, {},dict(relative_path='anchor.npz'),anchor))
    monkeypatch.setattr(builder,'remaining_precision_reservation',lambda s:645922816)
    monkeypatch.setattr(builder.shutil,'disk_usage',lambda p:SimpleNamespace(free=0))
    status=builder.build('reg','quota','never-materialize',check_only=True)
    assert status['status']=='waiting_for_joint_storage' and not status['execution_ready']
    assert not list(work.iterdir()) and not list(root.iterdir())
    with pytest.raises(ValueError,match='do not fit'):builder.build('reg','quota','never-materialize')
    assert not list(work.iterdir()) and not list(root.iterdir())
