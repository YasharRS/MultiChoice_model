import base64
import hashlib
import io
import json
import zipfile
import pytest
from tools.wang_source_overlay import assemble


def test_overlay_is_exactly_reproducible_and_leaves_equations_and_evidence_bound():
    files={'decision/model.py':b'original neurons','evidence_inputs/x':b'fixed evidence','worker.py':b'old'}
    source={'files':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}}
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for k,v in files.items():z.writestr(k,v)
        z.writestr('source_manifest.json',json.dumps(source))
    raw=stream.getvalue();digest=hashlib.sha256(raw).hexdigest()
    final=dict(source,files=dict(source['files'],**{'worker.py':hashlib.sha256(b'new readout').hexdigest()}))
    overlay=dict(source_manifest=final,replacements_base64={'worker.py':base64.b64encode(b'new readout').decode()})
    first=assemble(raw,digest,overlay);assert first==assemble(raw,digest,overlay)
    with zipfile.ZipFile(io.BytesIO(first)) as z:
        assert z.read('decision/model.py')==files['decision/model.py'] and z.read('evidence_inputs/x')==files['evidence_inputs/x']
        assert z.read('worker.py')==b'new readout' and z.testzip() is None
    with pytest.raises(ValueError,match='equations'):
        assemble(raw,digest,dict(overlay,replacements_base64={'decision/model.py':base64.b64encode(b'damaged').decode()}))
    with pytest.raises(ValueError,match='base source'):
        assemble(raw,'different',overlay)
