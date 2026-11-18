"""Prepare one fixed half-head R3 confirmation; never refit or submit.

The original immutable builder, numerical overlays and private-input checks are
retained. Separate strict R3 request/entry modules change only requested repeats.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,inspect,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import prepare_shared_rank_one_wang as original
from tools import shared_rank_one_wang_native as R1
from tools import shared_rank_one_wang_R3_native as R3

def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def support(path):
    assert pin(path)['sha256']=='4e42cdedf91b117ae522c982566c2fb17ad52dd740f09e81589241295b3d520e'
    spec=importlib.util.spec_from_file_location('_fixed_half_R3_input_support',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def replace(source,old,new):
    assert source.count(old)==1,(old,'Original immutable R1 builder boundary changed')
    return source.replace(old,new,1)

def builder(half):
    assert pin(original.__file__)['sha256']=='267183d9903ce1e7d8b17eb6671c18f367b6a75b894817e364ce3d4f9bccd9fb'
    source=inspect.getsource(original.prepare)
    source=replace(source,'slug = "t11-rank-one-"','slug = "t11-half-r3-"')
    source=replace(source,'schema="shared_K3_connector_native_request_v1"','schema="shared_K3_connector_native_R3_request_v1"')
    source=replace(source,'mode="bounded_shared_rank_one_K3_R1", accepted=False, repeat_ids=[0]','mode="bounded_shared_rank_one_K3_R3", accepted=False, repeat_ids=[0, 1, 2]')
    source=replace(source,'total_data_batches=54','total_data_batches=162')
    source=replace(source,'fresh_data_batches=54','fresh_data_batches=162')
    marker='    seed = dict(owner=owner,'
    source=replace(source,marker,'    overlays["tools/shared_rank_one_wang_native.py"] = (local/"shared_rank_one_wang_R3_native.py").read_bytes()\n'
        '    overlays["tools/shared_rank_one_wang_hosted_entry.py"] = (local/"shared_rank_one_wang_R3_hosted_entry.py").read_bytes()\n'+marker)
    source=replace(source,'deploy.notebook(run_dir / "fit.ipynb", capsule, overlays, "3class", lock["geometry"])',
        'half.half_notebook(deploy, run_dir / "fit.ipynb", capsule, overlays, "3class", lock["geometry"])')
    source=replace(source,'worker=pin(local / "shared_rank_one_wang_native.py")','worker=pin(local / "shared_rank_one_wang_R3_native.py")')
    source=replace(source,'hosted_entry=pin(local / "shared_rank_one_wang_hosted_entry.py")','hosted_entry=pin(local / "shared_rank_one_wang_R3_hosted_entry.py")')
    ns=dict(original.__dict__,__file__=__file__,worker=R3,half=half,OUTPUT_FORECAST=180*2**20)
    exec(compile(source,__file__+':strict_R3_builder','exec'),ns)
    return ns['prepare'],source

def prepare(args):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    half=support(args.half_support);study=read(args.study);confirmation=study['paired_R3_confirmation']
    assert confirmation['repeat_ids']==[0,1,2] and confirmation['freeze_same_head_and_theta0'] is True
    receipt=confirmation['independent_R1_review'];assert pin(receipt['path'])['sha256']==receipt['sha256']
    review=read(receipt['path']);assert review['status']=='passed' and review['accepted'] is False
    assert review['relative_R1_J_reduction_percent']>0 and all(x['all_five_point_guards_nonworse'] for x in review['records'][1]['comparisons'].values())
    with numerical_slot(state_lock,ROOT.parent/'work/native_intrinsic_observer_coordination'):
        half.load_half_export(args.input_manifest)
        function,source=builder(half);result=function(args)
    doc=read(result['deployment']['path']);plan=read(doc['plan']['path'])
    assert len({r['seed'] for r in plan['repeats'][:3]})==3 and [r['repeat'] for r in plan['repeats'][:3]]==[0,1,2]
    assert result['fresh_data_batches']==162 and doc['parents']==[]
    proof=dict(schema='fixed_half_K3_R3_local_preparation_v1',source=pin(__file__),support=pin(args.half_support),study=pin(args.study),deployment=result['deployment'],original_R1_builder=pin(original.__file__),generated_builder_sha256=hashlib.sha256(source.encode()).hexdigest(),frozen_head_input_manifest=pin(args.input_manifest),repeat_ids=[0,1,2],master_seeds=[r['seed'] for r in plan['repeats'][:3]],fresh_DATA_batches=162,fresh_nominal_control_batches=12,reference_and_candidate_paths=3240,repeat0_is_technical_replay_not_fourth_observation=True,all_physiological_worker_bytes_unchanged=True,new_fits=0,remote_submissions=0,accepted=False)
    target=Path(result['deployment']['path']).with_name('R3_preparation_proof.json')
    with target.open('x',encoding='utf8') as f:json.dump(proof,f,indent=2);f.write('\n')
    return dict(deployment=result['deployment'],proof=pin(target))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','study','input-manifest','private-input','base-repo','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',action='append',type=Path,default=[])
    print(json.dumps(prepare(p.parse_args())))
if __name__=='__main__':main()
