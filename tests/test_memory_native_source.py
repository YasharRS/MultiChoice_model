import io,json,hashlib,zipfile
import pytest
from decision.extended import ExtendedCircuit
from tools.prepare_memory_native_source import candidates,replace_evidence


def test_anchor_and_new_memory_keep_full_circuit_input_and_native_identity_distinct():
    rows=candidates('balanced-memory')
    assert [r['id'] for r in rows]==['coupling-0','coupling-3']
    assert rows[0]['evidence_case']=='reference-global-temporal' and rows[1]['evidence_case']=='balanced-memory'
    assert all(ExtendedCircuit.from_dict(r['circuit'])==ExtendedCircuit() and r['gain']==8 and r['window_ms']==1000 for r in rows)


def test_source_only_capsule_replaces_schedules_without_changing_executable_bytes(tmp_path):
    original=tmp_path/'old.zip';values={'decision/model.py':b'original full model','evidence_inputs/old.json':b'old'}
    source=dict(files={n:hashlib.sha256(v).hexdigest() for n,v in values.items()})
    with zipfile.ZipFile(original,'w') as z:
        for name,value in values.items():z.writestr(name,value)
        z.writestr('source_manifest.json',json.dumps(source))
    raw,manifest,retained=replace_evidence(original,{'evidence_inputs/new.json':b'new'})
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.read('decision/model.py')==b'original full model' and 'evidence_inputs/old.json' not in z.namelist()
        assert z.read('evidence_inputs/new.json')==b'new'
    with pytest.raises(ValueError):replace_evidence(original,{'decision/model.py':b'changed'})
