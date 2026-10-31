import hashlib,io,json,zipfile
import pytest
from tools.build_kernel_wang_jobs import repack,candidates
from decision.extended import ExtendedCircuit


def archive(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for name,value in files.items():z.writestr(name,value)
        z.writestr('source_manifest.json',json.dumps(dict(files={name:hashlib.sha256(value).hexdigest() for name,value in files.items()})))
    b.seek(0);return b


def test_sensory_transport_cannot_change_a_neuronal_runtime_byte():
    source={'decision/extended.py':b'physical core', 'behavioral/research/connector_gpu.py':b'full native driver',
        'bridge/evidence_capsule.py':b'old reader','evidence_inputs/old.npz':b'old drive'}
    wheels={'wheelhouse/manifest.json':b'pinned','wheelhouse/demo.whl':b'wheel bytes'}
    inputs={'evidence_inputs/manifest.json':b'new sensory manifest','evidence_inputs/training_review.json':b'proof'}
    raw,manifest=repack(archive(source),archive(wheels),inputs,b'new kernel reader')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in ('decision/extended.py','behavioral/research/connector_gpu.py'):
            assert z.read(name)==source[name]
            assert manifest['retained_runtime_sha256'][name]==hashlib.sha256(source[name]).hexdigest()
        assert z.read('bridge/evidence_capsule.py').startswith(b'from .kernel_capsule import')
        assert z.read('bridge/kernel_capsule.py')==b'new kernel reader'
        assert 'evidence_inputs/old.npz' not in z.namelist()
        assert z.testzip() is None and not manifest['contains_human_data']
    with pytest.raises(ValueError,match='executable'):
        repack(archive(source),archive(wheels),{'decision/extended.py':b'wrong'},b'reader')


def test_only_connector_and_two_prespecified_global_gains_change():
    values=candidates()
    assert [v['gain'] for v in values]==[8.,8.,16.]
    assert [v['evidence_case'] for v in values]==['reference-global-temporal','causal-kernel','causal-kernel']
    assert all(v['window_ms']==1000 and v['contrast']==1 and v['circuit']==ExtendedCircuit().to_dict() for v in values)
