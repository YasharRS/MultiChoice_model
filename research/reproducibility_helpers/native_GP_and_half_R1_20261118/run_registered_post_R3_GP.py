"""Run one registered local GP proposal under existing shared-slot/watchdog rules."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

NUM=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/vision_runtime/Scripts/python.exe")
COORD=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/native_intrinsic_observer_coordination")
LIFECYCLE_SHA="a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b"

def pin(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

def run(registration):
    registration=Path(registration).resolve();reg=json.loads(registration.read_bytes())
    assert reg["schema"]=="post_measured_R3_intrinsic_GP_policy_v1" and reg["authorized_local_proposal_only"] is True
    assert pin(__file__)["sha256"]==reg["launcher"]["sha256"]
    common_path=Path(reg["common_lifecycle"]["path"])
    assert pin(common_path)["sha256"]==reg["common_lifecycle"]["sha256"]==LIFECYCLE_SHA
    assert Path(reg["numerical_python"]).resolve()==NUM.resolve() and Path(reg["coordination_root"]).resolve()==COORD.resolve()
    assert 0<reg["worker_watchdog_seconds"]<=180
    for receipt in [reg["algorithm"],*reg["source_pins"]]:assert pin(receipt["path"])["sha256"]==receipt["sha256"]
    output=Path(reg["output"]).resolve();attempt=Path(str(output)+"_operational_01")
    assert not output.exists() and not attempt.exists(),"Preserve existing attempt; reconcile before any new run"
    attempt.mkdir();spec=importlib.util.spec_from_file_location("_registered_post_R3_GP_lifecycle",common_path)
    common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.ATTEMPT=attempt
    bootstrap=attempt/"no_network_bootstrap";bootstrap.mkdir()
    (bootstrap/"sitecustomize.py").write_text(common.network_bootstrap_source(),encoding="utf8",newline="\n")
    state=dict(schema="registered_post_R3_GP_runtime_v1",pid=os.getpid(),status="waiting_for_shared_numerical_slot",
        started_at=common.now(),registration=pin(registration),stages=[],maximum_numerical_workers=2,threads_per_worker=1,accepted=False)
    state_path=attempt/"runtime.json";common.save_state(state_path,state)
    try:
        with common.numerical_slot(common._lock_factory(),COORD,state,state_path):
            command=[str(NUM),"-B",reg["algorithm"]["path"],"--registration",str(registration)]
            common.run_child("one_registered_GP_proposal",command,reg["worker_watchdog_seconds"],time.monotonic()+reg["worker_watchdog_seconds"],state,state_path)
            report=output/"proposal_report.json";value=json.loads(report.read_bytes())
            assert value["registered_method"]["sha256"]==pin(registration)["sha256"]
            assert value["accepted"] is False and value["remote_operations"]==value["new_native_runs"]==0
            assert value["cost"]["threads"]==1
            state.update(status="registered_GP_proposal_complete",report=pin(report),finished_at=common.now());common.save_state(state_path,state)
        print(json.dumps(dict(report=pin(report),runtime=pin(state_path))));return 0
    except BaseException as error:
        state.update(status="failure_preserved_no_retry",error=repr(error),finished_at=common.now());common.save_state(state_path,state);raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--registration",type=Path,required=True)
    return run(p.parse_args().registration)

if __name__=="__main__":raise SystemExit(main())
