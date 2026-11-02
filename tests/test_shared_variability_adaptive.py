import base64,copy,hashlib,json,zlib
import pytest
from tools.build_shared_variability_adaptive import allocate,replace_bound_header


def proposals():
    return {task:dict(settings=[dict(id=f'own-{task}-{i}') for i in range(n)])
            for task,n in [('3class',6),('4class',10)]}


def test_native_distribution_keeps_every_own_proposal_once_across_five_accounts():
    inputs=proposals();jobs=allocate(inputs)
    assert [len(j['settings']) for j in jobs]==[3,3,4,3,3]
    assert len({j['account'] for j in jobs})==5
    for task in inputs:
        assert sorted(s['id'] for j in jobs if j['task']==task for s in j['settings'])==sorted(s['id'] for s in inputs[task]['settings'])
    foreign=copy.deepcopy(inputs);foreign['4class']['settings']*=3
    with pytest.raises(ValueError,match='limit'):allocate(foreign)
    empty=copy.deepcopy(inputs);empty['4class']['settings']=[]
    with pytest.raises(ValueError,match='empty'):allocate(empty)


def test_new_job_literal_retains_qualified_overlay_and_execution_body(tmp_path):
    private=tmp_path/'private.bin';private.write_bytes(b'unchanged scientific source')
    digest=hashlib.sha256(private.read_bytes()).hexdigest()
    old=dict(job='qualified',pilot_base_bundle_path=str(private),bundle_assembly=dict(base_sha256=digest),bundle_sha256=digest)
    def encode(value):return repr(base64.b64encode(zlib.compress(json.dumps(value).encode())).decode())
    header='import base64,hashlib,json,zlib\n'
    header+='JOB=json.loads(zlib.decompress(base64.b64decode('+encode(old)+')))\n'
    header+='OVERLAY={"unchanged":True}\ndef assemble(raw,expected,overlay):\n    assert hashlib.sha256(raw).hexdigest()==expected and overlay["unchanged"]\n    return raw\n'
    suffix='_inputs=[]\n# original assembly and bootstrap stay here\n'
    new=dict(old,job='adaptive',native_settings=[.3515625,1.39453125])
    actual=replace_bound_header(header+suffix,old,new)
    assert actual.split('_inputs=[',1)[1]==(header+suffix).split('_inputs=[',1)[1]
    assert actual.split('def assemble',1)[1]==(header+suffix).split('def assemble',1)[1]
    with pytest.raises(ValueError,match='old bound job'):replace_bound_header(header+suffix,dict(old,job='foreign'),new)
    altered=dict(new,bundle_sha256='0'*64)
    with pytest.raises(ValueError,match='qualified source'):replace_bound_header(header+suffix,old,altered)
