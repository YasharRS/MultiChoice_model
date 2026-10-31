import zipfile
import pytest
from tools.prepare_wang_wheelhouse import wheel_info


def test_wheel_audit_uses_distribution_metadata_not_vendored_package_metadata(tmp_path):
    path=tmp_path/'example-1.0-py3-none-any.whl'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('example-1.0.dist-info/METADATA','Name: example\nVersion: 1.0\nRequires-Python: >=3.12\n')
        archive.writestr('example/_vendor/other-2.0.dist-info/METADATA','Name: other\nVersion: 2.0\n')
    record=wheel_info(path)
    assert record['distribution']=='example' and record['version']=='1.0' and record['interpreters']==['py3']
    assert record['requires_python']=='>=3.12'
    bad=tmp_path/'different-1.0-py3-none-any.whl';bad.write_bytes(path.read_bytes())
    with pytest.raises(ValueError):wheel_info(bad)
