import hashlib,io,json,zipfile
import pytest
from tools.build_frozen_case_wang import candidates,repack
from decision.extended import ExtendedCircuit


def archive(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for name,value in files.items():z.writestr(name,value)
        z.writestr('source_manifest.json',json.dumps(dict(files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})))
    b.seek(0);return b


def test_actual_wang_input_and_intrinsic_controls_are_distinct_one_factor_changes():
    rows=candidates();base=rows[0]
    assert len(rows)==5 and all(r['evidence_case']=='causal-kernel' and r['contrast']==1 for r in rows)
    assert base['circuit']==ExtendedCircuit().to_dict()
    assert rows[1]['gain']==16 and rows[2]['window_ms']==500
    assert rows[3]['circuit']['w_plus']==1.4 and rows[3]['circuit']['w_minus']>base['circuit']['w_minus']
    assert rows[4]['circuit']['inhibition_scale']==1.2
    for row in rows[1:]:
        factors=[row[k]!=base[k] for k in ('gain','window_ms','circuit')]
        assert sum(factors)==1


def test_new_case_source_changes_only_sensory_reader_preserving_native_solver_and_parity():
    old={'decision/model.py':b'full original solver','validation_evidence/tunable/a.npz':b'independent CPU fixtures',
         'behavioral/research/connector_gpu.py':b'validated native schedule runtime',
         'bridge/evidence_capsule.py':b'old reader','evidence_inputs/old.npz':b'old schedule',
         'wheelhouse/pinned.whl':b'offline wheel'}
    inputs={'evidence_inputs/manifest.json':b'new exact weight AND activation identity'}
    raw,m=repack(archive(old),inputs,b'new exact case reader')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for n in old:
            if n.startswith('evidence_inputs/') or n=='bridge/evidence_capsule.py':continue
            assert z.read(n)==old[n] and m['retained_runtime_sha256'][n]==hashlib.sha256(old[n]).hexdigest()
        assert z.read('bridge/evidence_capsule.py').startswith(b'from .frozen_case_capsule import')
        assert 'evidence_inputs/old.npz' not in z.namelist()
        assert not m['contains_human_data'] and not m['contains_snn_conv_weights']
        assert m['contains_connector_weights'] and z.testzip() is None
    with pytest.raises(ValueError,match='sensory'):
        repack(archive(old),{'decision/model.py':b'light circuit'},b'reader')
    with pytest.raises(ValueError,match='sensory'):
        repack(archive(old),{'evidence_inputs/../../bad':b'x'},b'reader')
