import hashlib,json,zipfile
from pathlib import Path
import pytest
from tools.native_code_payload import with_code_file

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixture(tmp_path,role='native_parameter_search_code_overlay_v1',supervised=False,name='behavioral/research/new_code.py'):
    raw=b'print(1)';h=hashlib.sha256(raw).hexdigest();base=tmp_path/'base.zip';patch=tmp_path/'patch.zip'
    bm={'files':{'behavioral/old.py':h}}
    pm=dict(files={name:h},package_role=role,contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,human_supervision_used=supervised)
    for path,m,files in ((base,bm,{'behavioral/old.py':raw}),(patch,pm,{name:raw})):
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('source_manifest.json',json.dumps(m))
            for n,b in files.items():z.writestr(n,b)
    final={'files':dict(bm['files'],**pm['files']),'human_supervision_used':False}
    return base,patch,dict(source_manifest=final,replacements_base64={})

def test_code_only_assembly_and_immutable_destination(tmp_path):
    b,p,o=fixture(tmp_path);out=tmp_path/'out.zip'
    assert with_code_file(b,digest(b),o,p,digest(p),out)==digest(out)
    with pytest.raises(FileExistsError):with_code_file(b,digest(b),o,p,digest(p),out)

@pytest.mark.parametrize('kwargs',[{'role':'qualified_code_and_human_heads_overlay_v1'}, {'supervised':True},{'name':'human_evidence/targets.npy'}])
def test_visual_only_contract_rejects_wrong_scope(tmp_path,kwargs):
    b,p,o=fixture(tmp_path,**kwargs)
    with pytest.raises(ValueError):with_code_file(b,digest(b),o,p,digest(p),tmp_path/'out.zip')
