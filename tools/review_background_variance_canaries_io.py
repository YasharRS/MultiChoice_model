"""Re-review preserved native canaries with unchanged checks and long-path IO."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import collect_background_variance_construction as collector
from tools import review_background_variance_construction_canaries as original
from tools.windows_artifact_inventory import WindowsArtifactInventory,verify_source
from tools.vision_artifacts import sha256_file
from tools.kaggle_parallel_vision import write_json


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha256_file(path))


def review(jobs,state,output,registration):
    jobs,state,output,registration=map(lambda p:Path(p).resolve(),(jobs,state,output,registration))
    reg=json.loads(registration.read_text(encoding='utf-8'))
    if reg['jobs']!=bind(jobs) or reg['terminal_state']!=bind(state):
        raise ValueError('Preserved exact-v1 canaries and original terminal state required')
    for name,digest in reg['source_sha256'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Registered I/O-only reviewer source changed')
    proof=verify_source()
    old=collector.Inventory
    try:
        collector.Inventory=WindowsArtifactInventory
        result=original.review(jobs,state,output)
    finally:collector.Inventory=old
    result.update(postprocessing_IO_registration=bind(registration),artifact_IO_source_proof=proof,
        original_failed_review=reg['failed_review'],new_simulations=0,new_behavioral_fits=0,
        original_inventory_and_payloads_unchanged=True)
    write_json(output/'review.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('jobs','state','output','registration'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=review(a.jobs,a.state,a.output,a.registration)
    print(json.dumps(dict(status=r['status'],physics=r['actual_CUDA_CPU_anchor_concurrency_verified'],
        eligible=r['native_control_eligible'],continue_four=r['remaining_four_shards_allowed'])))
    raise SystemExit(0 if r['actual_CUDA_CPU_anchor_concurrency_verified'] else 2)
