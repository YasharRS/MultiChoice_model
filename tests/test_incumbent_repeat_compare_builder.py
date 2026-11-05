from pathlib import Path
from types import SimpleNamespace
import hashlib,json,zipfile
import numpy as np
import pytest
from tools import build_incumbent_repeat_compare_jobs as builder
from tools import preflight_incumbent_repeat_compare_jobs as preflight


def test_joint_forecast_preserves_all_banks_archive_and_save_reserve():
    sizes={'one.py':21000,'data.npz':7_000_000,'source_manifest.json':1200}
    expected=sum(sizes.values())+builder.zip_upper_bound(sizes)+2*80*4*1024**2+128*1024**2+512*1024**2+8*1024**2
    value=builder.forecast(sizes,expected,0)
    assert value['required_bytes']==expected and value['fits']
    assert value['temporary_backup_archive_reserve']==128*1024**2
    assert value['save_reserve_bytes']==512*1024**2
    assert not value['compression_ratio_assumed']
    assert builder.forecast(sizes,expected-1,0)['deficit_bytes']==1
    live=builder.forecast(sizes,expected,builder.LIVE_PRECISION_OUTPUT_BYTES)
    assert not live['fits'] and live['deficit_bytes']==builder.LIVE_PRECISION_OUTPUT_BYTES


def test_zip_bound_covers_incompressible_members_and_unicode_headers(tmp_path):
    rng=np.random.default_rng(31)
    members={'code.py':b'z'*100000,'raw/اندازه.bin':rng.bytes(655370),'empty':b''}
    path=tmp_path/'source.zip'
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,payload in members.items():z.writestr(name,payload)
    assert path.stat().st_size<=builder.zip_upper_bound({n:len(b) for n,b in members.items()})
    with pytest.raises(ValueError):builder.zip_upper_bound({'raw':-1})


def test_canonical_source_names_cannot_escape_windows_portable_root():
    for name in ('','/absolute','../escape','a/../escape','C:/escape','C:relative','a\\escape','a//empty','./file'):
        with pytest.raises(ValueError):builder.safe_member(name)
    assert builder.safe_member('validation_evidence/fixture.npz')=='validation_evidence/fixture.npz'


def test_unsafe_check_and_build_create_no_capsules_or_directories(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();work=tmp_path/'work';work.mkdir()
    bundle=tmp_path/'parent.zip';payload=b'original';h=hashlib.sha256(payload).hexdigest()
    sm=dict(files={'original.py':h},contains_human_data=False,human_outcomes_included=False,
        contains_vision_weights=False,human_response_targets_included=False,raw_human_records_included=False)
    with zipfile.ZipFile(bundle,'x') as z:z.writestr('original.py',payload);z.writestr('source_manifest.json',json.dumps(sm))
    raw=tmp_path/'fixture.npz';raw.write_bytes(b'rawfixture')
    job=dict(bundle_path=str(bundle),bundle_sha256=builder.bind(bundle)['sha256'])
    static=({},job,{}, {},dict(relative_path='a1.npz'),raw)
    variant=({},job,{}, {},dict(relative_path='a15.npz'),raw)
    monkeypatch.setattr(builder,'ROOT',root);monkeypatch.setattr(builder,'WORK',work)
    monkeypatch.setattr(builder,'inputs',lambda *args:({'live_precision_reservation':{}},static,variant,{}))
    monkeypatch.setattr(builder,'SOURCE_CONTRACT',())
    monkeypatch.setattr(builder,'remaining_precision_reservation',lambda _:0)
    monkeypatch.setattr(builder.shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    check=builder.build('reg','quota','no-output',check_only=True)
    assert check['status']=='waiting_for_joint_storage' and not check['execution_ready']
    assert not list(root.iterdir()) and not list(work.iterdir())
    with pytest.raises(ValueError,match='nothing materialized'):builder.build('reg','quota','no-output')
    assert not list(root.iterdir()) and not list(work.iterdir())


class Physical:
    def __init__(self,a):self.a=a
    def to_dict(self):return dict(sensory_event_scale=self.a,unchanged_intrinsic=1.)


def prepared_inputs(monkeypatch,a):
    e=np.zeros((20,30,4));e[0,0,1]=2.;e[0,29,2]=3.
    old=np.zeros((30000,20,4));edges=np.rint(np.linspace(50,1050,31)/.1).astype(int)
    for t,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):old[lo:hi]=e[:,t,:]*8.
    monkeypatch.setattr(preflight,'a1_input',lambda *args:(e.copy(),8.,[0],Physical(1.),old,{}))
    batch=dict(setting=dict(circuit=Physical(a).to_dict()))
    actual=(e.copy(),8./a,[0],Physical(a),old/a,{})
    return batch,actual


def test_mean_matching_ordered_bins_and_zero_padding_accept_both_locked_cases(monkeypatch):
    for a in (1.,1.5):
        batch,actual=prepared_inputs(monkeypatch,a)
        maximum,error=preflight.independent_input_check(None,batch,None,actual)
        assert maximum==24./a and error<2e-12


def test_uncompensated_rate_and_future_evidence_in_earlier_bin_are_rejected(monkeypatch):
    batch,actual=prepared_inputs(monkeypatch,1.5)
    bad=list(actual);bad[4]=actual[4]*1.5
    with pytest.raises(AssertionError):preflight.independent_input_check(None,batch,None,tuple(bad))
    bad=list(actual);bad[4]=actual[4].copy();bad[4][500,0,2]=actual[4][10499,0,2]
    with pytest.raises(AssertionError):preflight.independent_input_check(None,batch,None,tuple(bad))
