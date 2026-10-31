from copy import deepcopy
import hashlib
import json
import zipfile
import pytest
from decision.extended import ExtendedCircuit
from tools.audit_memory_native_anchor import extension_payloads,anchor_signature


def capsule(path,payloads,case):
    payloads=dict(payloads,**{'evidence_inputs/manifest.json':json.dumps({'tasks':{'3class':{'cases':case}}}).encode()})
    manifest={'files':{p:hashlib.sha256(v).hexdigest() for p,v in payloads.items()}}
    with zipfile.ZipFile(path,'w') as z:
        for p,v in payloads.items():z.writestr(p,v)
        z.writestr('source_manifest.json',json.dumps(manifest))


def test_new_case_cannot_hide_changed_old_evidence_or_runtime(tmp_path):
    old=tmp_path/'old.zip';new=tmp_path/'new.zip'
    data={'worker.py':b'same runtime','evidence_inputs/old.npz':b'same old evidence'}
    capsule(old,data,{'old':{'scale95':1}})
    capsule(new,dict(data,**{'evidence_inputs/new.npz':b'new'}),{'old':{'scale95':1},'new':{}})
    assert extension_payloads(old,new)['unchanged_runtime_files']==1
    capsule(new,dict(data,**{'evidence_inputs/old.npz':b'changed'}),{'old':{'scale95':1},'new':{}})
    with pytest.raises(ValueError,match='bytes changed'):extension_payloads(old,new)
    capsule(new,data,{'old':{'scale95':2}})
    with pytest.raises(ValueError,match='metadata changed'):extension_payloads(old,new)


def test_anchor_matching_keeps_source_noise_and_replica_slot():
    batch=dict(phase='intrinsic_search',setting=dict(id='coupling-0',evidence_case='reference-global-temporal',
        mapping_sha256='fixed',gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict()),items=[None]*20)
    batch['items'][0]=dict(source_id='cow/a',label=0,split='test_noisy',noise_level=.68,repeat=0,expected_slot=0)
    key=anchor_signature(batch);other=deepcopy(batch);other['index']=200
    assert anchor_signature(other)==key
    other['items'][0]['noise_level']=.92
    assert anchor_signature(other)!=key
    other=deepcopy(batch);other['items'][1]=other['items'][0];other['items'][0]=None
    with pytest.raises(ValueError,match='alignment'):anchor_signature(other)
