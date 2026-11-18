"""Build one truthful fixed-half-head intrinsic comparison; never submit."""
from __future__ import annotations
import argparse,hashlib,inspect,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import prepare_shared_rank_one_wang as original
from tools import fixed_half_head_timing_native as native
from tools import fixed_half_head_timing_fixture as fixture
from tools.prepare_shared_K3_half_R3 import support,pin,read,replace

PARENT_BUILDER_SHA256='267183d9903ce1e7d8b17eb6671c18f367b6a75b894817e364ce3d4f9bccd9fb'

def builder(half):
    assert pin(original.__file__)['sha256']==PARENT_BUILDER_SHA256
    source=inspect.getsource(original.prepare)
    changes=[('registered["schema"] == "shared_K3_connector_native_study_v1"','registered["schema"] == "fixed_half_K3_timing_native_study_v1"'),
        ('slug = "t11-rank-one-"','slug = "t11-half-time-"'),
        ('schema="shared_K3_connector_native_request_v1"','schema="fixed_half_K3_timing_native_request_v1"'),
        ('mode="bounded_shared_rank_one_K3_R1"','mode="exploratory_fixed_half_head_E_tau20_to24_R1"'),
        ('schema="shared_K3_connector_progress_binding_v1"','schema="fixed_half_K3_timing_progress_binding_v1"'),
        ('schema="shared_K3_connector_local_preparation_v1"','schema="fixed_half_K3_timing_local_preparation_v1"'),
        ('worker=pin(local / "shared_rank_one_wang_native.py")','worker=pin(local / "fixed_half_head_timing_native.py")'),
        ('hosted_entry=pin(local / "shared_rank_one_wang_hosted_entry.py")','hosted_entry=pin(local / "fixed_half_head_timing_hosted_entry.py")'),
        ('b"from tools.shared_rank_one_wang_hosted_entry import run\\n"','b"from tools.fixed_half_head_timing_hosted_entry import run\\n"'),
        ('deploy.notebook(run_dir / "fit.ipynb", capsule, overlays, "3class", lock["geometry"])',
         'half.half_notebook(deploy, run_dir / "fit.ipynb", capsule, overlays, "3class", lock["geometry"])')]
    for a,b in changes:source=replace(source,a,b)
    marker='    seed = dict(owner=owner,'
    source=replace(source,marker,
        '    for name in ("fixed_half_head_timing_native.py","fixed_half_head_timing_fixture.py","fixed_half_head_timing_hosted_entry.py"):\n'
        '        overlays["tools/"+name]=(local/name).read_bytes()\n'
        '    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay(overlays["decision/sized_kinetic_validation.py"].decode()).encode()\n'+marker)
    source=replace(source,'    worker.validate_request(request)\n',
        '    request.update(parameters_by_role=worker.parameters_by_role(),\n'
        '        research_head_status="unqualified_R3_research_head_neutral_tie_SEM_unresolved",\n'
        '        parent_R3_review_sha256=worker.PARENT_REVIEW_SHA256,timing_review_sha256=worker.TIMING_REVIEW_SHA256)\n'
        '    worker.validate_request(request)\n')
    namespace=dict(vars(original),__file__=__file__,ROOT=ROOT,worker=native,fixture=fixture,half=half,OUTPUT_FORECAST=75*2**20)
    exec(compile(source,__file__+':pinned_builder','exec'),namespace)
    return namespace['prepare'],source

def prepare(args):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    study=read(args.study);hypothesis=study['hypothesis'];assert pin(hypothesis['path'])==hypothesis
    hyp=read(hypothesis['path']);assert hyp['exact_proposed_difference']==dict(parameter='excitatory_tau_ms',reference=20.,candidate=24.,units='ms')
    assert study['schema']=='fixed_half_K3_timing_native_study_v1' and study['remote_submissions']==0 and not study['accepted']
    assert study['parameters_by_role']==native.parameters_by_role() and study['research_head_qualified'] is False
    for receipt in (study['parent_R3_independent_review'],study['timing_independent_review']):assert pin(receipt['path'])==receipt
    assert study['parent_R3_independent_review']['sha256']==native.PARENT_REVIEW_SHA256
    assert study['timing_independent_review']['sha256']==native.TIMING_REVIEW_SHA256
    half=support(args.half_support)
    with numerical_slot(state_lock,ROOT.parent/'work/native_intrinsic_observer_coordination'):
        half.load_half_export(args.input_manifest)
        function,source=builder(half);result=function(args)
    deployment=read(result['deployment']['path'])
    proof=dict(schema='fixed_half_K3_timing_preparation_proof_v1',source=pin(__file__),half_support=pin(args.half_support),
        study=pin(args.study),deployment=result['deployment'],parent_builder=pin(original.__file__),
        generated_builder_sha256=hashlib.sha256(source.encode()).hexdigest(),
        input_manifest=pin(args.input_manifest),DATA_evidence_identical_across_arms=True,
        parameters_by_role=native.parameters_by_role(),fresh_DATA_batches=54,fresh_DATA_paths=1080,
        candidate_CPU_CUDA_fixture_cases=sorted(fixture.CASES),fixture_execution_pending=True,
        research_head_qualified=False,new_fits=0,remote_submissions=0,accepted=False)
    path=Path(result['deployment']['path']).with_name('timing_preparation_proof.json')
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(proof,f,indent=2);f.write('\n')
    return dict(deployment=result['deployment'],proof=pin(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','study','input-manifest','private-input','base-repo','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',action='append',type=Path,default=[])
    print(json.dumps(prepare(p.parse_args())))
if __name__=='__main__':main()
