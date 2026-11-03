"""New physical source role cannot bypass old human-data and path guards."""
from pathlib import Path
import hashlib,json,zipfile
import pytest
from tools.background_variance_payload import with_code_file as legacy_assembler
from tools.background_variance_construction_payload import with_code_file as construction_assembler
from tools.native_code_payload import with_code_file as original_assembler


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package(tmp,role='native_background_variance_overlay_v1',name='decision/background_variance.py',human=False):
    bm={'files':{'decision/model.py':hashlib.sha256(b'original').hexdigest()}}
    pm=dict(package_role=role,human_supervision_used=False,contains_human_data=human,
            human_outcomes_included=False,contains_vision_weights=False,
            files={name:hashlib.sha256(b'newphysicalcontrol').hexdigest()})
    base=tmp/'base.zip';patch=tmp/'patch.zip'
    with zipfile.ZipFile(base,'w') as z:
        z.writestr('source_manifest.json',json.dumps(bm));z.writestr('decision/model.py',b'original')
    with zipfile.ZipFile(patch,'w') as z:
        z.writestr('source_manifest.json',json.dumps(pm));z.writestr(name,b'newphysicalcontrol')
    overlay=dict(source_manifest=dict(files=dict(bm['files'],**pm['files']),human_supervision_used=False),replacements_base64={})
    return base,sha(base),overlay,patch,sha(patch),tmp/'final.zip'


@pytest.mark.parametrize('with_code_file',[legacy_assembler,construction_assembler])
def test_new_declared_physics_role_assembles_exact_original_and_added_bytes(tmp_path,with_code_file):
    args=package(tmp_path);digest=with_code_file(*args)
    assert digest==sha(args[-1])
    with zipfile.ZipFile(args[-1]) as z:
        assert z.read('decision/model.py')==b'original'
        assert z.read('decision/background_variance.py')==b'newphysicalcontrol'


@pytest.mark.parametrize('kwargs',[dict(role='native_parameter_search_code_overlay_v1'),dict(human=True),dict(name='decision/model.py'),dict(name='decision/background_variance.py_extra')])
@pytest.mark.parametrize('with_code_file',[legacy_assembler,construction_assembler])
def test_new_assembler_rejects_wrong_role_humans_and_unregistered_physics(tmp_path,kwargs,with_code_file):
    with pytest.raises(ValueError):with_code_file(*package(tmp_path,**kwargs))


def test_original_visual_only_assembler_keeps_its_original_scope(tmp_path):
    with pytest.raises(ValueError):original_assembler(*package(tmp_path))


def test_only_new_assembler_accepts_the_named_construct_once_graph(tmp_path):
    args=package(tmp_path,name='decision/variable_background_graph.py')
    with pytest.raises(ValueError):legacy_assembler(*args)
    assert construction_assembler(*args)==sha(args[-1])
