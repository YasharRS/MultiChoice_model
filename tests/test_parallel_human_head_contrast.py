from pathlib import Path
import hashlib,io,json,zipfile
import pytest
from tools.human_head_contrast_source import derive
from tools.human_head_payload import with_heads,with_heads_file
from behavioral.research.human_head_contrast_plan import make_plan,CONDITIONS,dispatch

ROOT=Path(__file__).resolve().parents[1]


def test_protected_executor_and_raw_verifier_sources_are_exact_derivations():
    for kind in ('gpu','validation'):
        raw=(ROOT/f'behavioral/research/input_compression_{kind}.py').read_bytes()
        assert derive(raw,kind)==(ROOT/f'behavioral/research/human_head_contrast_{kind}.py').read_bytes()
        with pytest.raises(ValueError):derive(raw+b'\n',kind)
    entry=(ROOT/'tools/human_head_contrast_collect_entry.py').read_text();entry=entry[entry.index('def collect('):]
    assert derive((ROOT/'tools/collect_human_bridge_native.py').read_bytes(),'collector')+entry==(ROOT/'tools/collect_human_head_contrast.py').read_text()


def test_three_shards_cover_exact4320paths_without_extra_repeats():
    from tests.test_shared_variability_native import inputs
    cap,reference,_=inputs(3);cap.human_contexts={h:{} for h in ('source_0','source_2','source_3','subject_4')};cap.cases.update({h:dict(mapping_sha256=h) for h in cap.human_contexts})
    seen=set()
    for ids in ((0,1,2),(3,4,5),(6,7)):
        p=make_plan(cap,'3class',reference,[CONDITIONS[i] for i in ids]);assert len(p['batches'])==3+27*len(ids)
        for batch in p['batches'][3:]:
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=batch['setting']['id'],item['index'];assert key not in seen;seen.add(key)
                assert item['expected_slot']==slot and item['repeat']==0
        assert set(sum(dispatch(p)['batches_by_gpu'].values(),[]))==set(range(len(p['batches'])))
    assert len(seen)==4320


def test_small_private_patch_reconstructs_the_full_source_and_rejects_tampering(tmp_path):
    def package(files,extra=None):
        m=dict(files={n:hashlib.sha256(raw).hexdigest() for n,raw in files.items()},**(extra or {}));b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:
            for n,raw in files.items():z.writestr(n,raw)
            z.writestr('source_manifest.json',json.dumps(m))
        return b.getvalue(),m
    base,bm=package({'decision/original.py':b'unchanged'})
    patch,pm=package({'human_evidence/head.npy':b'fixedhead','bridge/adapter.py':b'newhook'},dict(package_role='qualified_code_and_human_heads_overlay_v1',contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False))
    final=dict(files=dict(bm['files'],**pm['files']));overlay=dict(source_manifest=final,replacements_base64={})
    raw=with_heads(base,hashlib.sha256(base).hexdigest(),overlay,patch,hashlib.sha256(patch).hexdigest())
    with zipfile.ZipFile(io.BytesIO(raw)) as z:assert z.read('decision/original.py')==b'unchanged' and z.read('human_evidence/head.npy')==b'fixedhead'
    a=tmp_path/'base.zip';b=tmp_path/'patch.bin';c=tmp_path/'final.zip';a.write_bytes(base);b.write_bytes(patch)
    result=with_heads_file(a,hashlib.sha256(base).hexdigest(),overlay,b,hashlib.sha256(patch).hexdigest(),c)
    assert result==hashlib.sha256(raw).hexdigest() and c.read_bytes()==raw
    with pytest.raises(ValueError):with_heads(base,hashlib.sha256(base).hexdigest(),overlay,patch+b'bad',hashlib.sha256(patch).hexdigest())
