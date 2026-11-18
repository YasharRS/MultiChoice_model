from copy import deepcopy
import pytest
from tools import prepare_verified_W0_intrinsic_GP as route


def private_input():
    payload=dict(remote_name="W0_wang_fit_v50_input.bin",bytes=2756538,sha256=route.CAPSULE)
    dataset=route.OWNER+"/w0-wang-v50-"+route.CAPSULE[:12]
    return dict(status="verified_private_v1",plan=dict(task="4class",account=route.OWNER,
        profile=route.OWNER,credential_store="os_keychain",private=True,expected_version=1,
        dataset=dataset,file=deepcopy(payload)),readback=deepcopy(payload),
        remote=dict(dataset=dataset,version=1,is_private=True,pages=1,files=1))


def test_only_exact_private_same_owner_bytes_may_be_routed():
    value=private_input()
    assert route.validate_input(value)==dict(account=route.OWNER,profile=route.OWNER,credential_store="os_keychain")
    for section,key,replacement in [("plan","account","another_owner"),("plan","profile","shared_default"),
            ("plan","credential_store","shared_file"),("remote","is_private",False),
            ("remote","version",2),("remote","files",2),("readback","sha256","0"*64)]:
        wrong=deepcopy(value);wrong[section][key]=replacement
        with pytest.raises(ValueError,match="exact same-owner private W0 input"):
            route.validate_input(wrong)
