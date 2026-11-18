"""Route one reviewed W0 GP request to a registered isolated compute owner.

The frozen intrinsic builder's source and all numerical/worker/collector checks
remain unchanged. Only its local account_identity function is supplied with the
explicit verified owner; no source file, credential file or active profile is
changed. Fresh-only: no foreign private parent or cache is attached.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import intrinsic_filtered_wang_gpu as frozen

OWNER="mehrdaddolatabadi"
CAPSULE="4cb272f465253c6ecc6d3bb7f6c6d269cb7aa165aa72f16ab895daff664892f3"
PROFILE_SOURCE="90ef8ed46ca354a4fd9434f85fbc2cc0747fe44e097f6672c0fdccab8cc04435"

def require(value,message):
    if not value:raise ValueError(message)

def pin(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

def checked(receipt):
    require(pin(receipt["path"])["sha256"]==receipt["sha256"],"Pinned route/proposal evidence changed")
    return json.loads(Path(receipt["path"]).read_bytes())

def validate_input(body):
    payload=dict(remote_name="W0_wang_fit_v50_input.bin",bytes=2756538,sha256=CAPSULE)
    dataset=OWNER+"/w0-wang-v50-"+CAPSULE[:12]
    plan=body["plan"]
    require(body["status"]=="verified_private_v1" and plan["task"]=="4class"
            and plan["account"]==plan["profile"]==OWNER and plan["credential_store"]=="os_keychain"
            and plan["private"] is True and plan["expected_version"]==1 and plan["dataset"]==dataset
            and plan["file"]==body["readback"]==payload
            and body["remote"]==dict(dataset=dataset,version=1,is_private=True,pages=1,files=1),
            "The existing exact same-owner private W0 input must be fully verified")
    return dict(account=OWNER,profile=OWNER,credential_store="os_keychain")

def prepare(base_repo,prepared,next_request,history,output,*,input_route,GP_review,active_deployments=()):
    route_pin=pin(input_route);auth=validate_input(checked(route_pin))
    profile_path=ROOT/"tools/kaggle_parallel_vision.py"
    require(pin(profile_path)["sha256"]==PROFILE_SOURCE,"Isolated profile implementation changed")
    profiles=frozen._load("kaggle_parallel_vision.py")
    profile=profiles.registered_profiles().get(OWNER,{})
    require(profile.get("name")==profile.get("config_dir")==OWNER and profile.get("role")=="compute"
            and profile.get("credential_store")=="os_keychain","Current registered isolated compute owner required")
    review_pin=pin(GP_review);review=checked(review_pin)
    require(review["status"]=="passed" and review["accepted"] is False
            and review["next_request"]["sha256"]==pin(next_request)["sha256"]
            and review["history"]["sha256"]==pin(history)["sha256"],"Independent exact GP proposal review required")
    envelope=checked(pin(next_request))
    require(envelope["kind"]=="intrinsic_Bayesian_R1_step" and envelope["task"]=="4class"
            and all(t["repeat_ids"]==[0] for t in envelope["native_request"]["trials"]),"One actual full W0 GP R1 pair required")
    for name,expected in frozen.FROZEN_ADAPTIVE.items():
        require(frozen.sha(frozen.HERE/name)==expected,"Frozen builder dependency changed")
    function,source=frozen.prepare_function()
    original_identity=function.__globals__["account_identity"]
    def identity(account):
        require(account==OWNER,"This route authorizes one exact owner only")
        return dict(auth)
    function.__globals__["account_identity"]=identity
    try:
        result=function(base_repo,prepared,next_request,history,output,OWNER,parent_banks=(),active_deployments=active_deployments)
    finally:
        function.__globals__["account_identity"]=original_identity
    deployment=checked(result["deployment"])
    require(deployment["parents"]==[] and deployment["job"]["account"]==OWNER
            and deployment["job"]["credential_store"]=="os_keychain"
            and result["execution_binding"]["cached_data_batches"]==0,
            "Fresh route must not restore a foreign parent/cache")
    proof=dict(schema="verified_new_owner_W0_intrinsic_GP_route_v1",owner=OWNER,input_route=route_pin,
        GP_review=review_pin,deployment=result["deployment"],prepared_run=result["prepared_run"],
        next_request=result["next_request"],history=result["history"],source=pin(__file__),
        original_builder=pin(ROOT/"tools/intrinsic_filtered_wang_gpu.py"),
        original_function_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        account_identity_override_only=True,numerical_worker_collector_sources_unchanged=True,
        no_shared_credentials_changed=True,parents=[],target_values_uploaded=False,raw_human_uploaded=False,
        remote_submissions=0,accepted=False)
    path=Path(result["deployment"]["path"]).with_name("verified_compute_owner_route.json")
    with path.open("x",encoding="utf8") as f:json.dump(proof,f,indent=2);f.write("\n")
    return dict(result,verified_compute_owner_route=pin(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo","prepared","next-request","history","output","input-route","GP-review"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--active-deployment",type=Path,action="append",default=[])
    a=p.parse_args()
    print(json.dumps(prepare(a.base_repo,a.prepared,a.next_request,a.history,a.output,
        input_route=a.input_route,GP_review=a.GP_review,active_deployments=a.active_deployment)))

if __name__=="__main__":main()
