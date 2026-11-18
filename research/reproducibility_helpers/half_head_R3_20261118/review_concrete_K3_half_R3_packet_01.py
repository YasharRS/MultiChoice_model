"""Independently compare actual R3 package to frozen input and worker bytes."""
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
APPROVED=REPO.parent/'Multichoice_goal38_approved_c119e37'
sys.path.insert(0,str(REPO))
from tools import prepare_shared_K3_half_R3 as preparation
from tools import collect_shared_K3_half_R3 as collection
from tools import collect_shared_rank_one_wang as original
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def main():
    dep=BASE/'work/k3_half_R3_01/arminarabi/t11-half-r3-d94875f42809/deployment.json'
    assert pin(dep)['sha256']=='855f476c98f2084378c5159cd57cfd9a8d54dea440feeb9c32116040bfef0d0e'
    doc=read(dep);prep=read(dep.with_name('local_preparation.json'))
    half=preparation.support(IND/'half_rank_one_preparation_01/half_rank_one_support_01.py')
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        inputs=half.load_half_export(prep['candidate_input']['path'])
        namespace,sources,raw=collection.collector(half)
        deploy,audit=original.adaptive.modules(APPROVED)
        actual=original.rank_one_uploaded_overlay(audit,doc)
        expected=namespace['expected_overlay'](APPROVED,deploy,doc,prep,inputs)
        assert actual==expected and prep['overlay_hashes']=={k:hashlib.sha256(v).hexdigest() for k,v in actual.items()}
        half.verify_half_bootstrap(deploy,doc,actual,inputs)
        prior=read(BASE/'work/k3_rank_one_half_n1/arminarabi/t11-rank-one-80bee3be0308/deployment.json')
        old=original.rank_one_uploaded_overlay(audit,prior)
        physical=[name for name in old if name.endswith('.py') and name not in ('tools/shared_rank_one_wang_native.py','tools/shared_rank_one_wang_hosted_entry.py')]
        assert all(actual[name]==old[name] for name in physical)
        for name in ('candidate_evidence.npy','paired_plan.json','base_job.json'):assert actual[name]==old[name]
        assert doc['request']['input_identity']==prior['request']['input_identity']
        assert doc['request']['repeat_ids']==[0,1,2] and prior['request']['repeat_ids']==[0]
        plan=json.loads(actual['paired_plan.json']);seeds=[r['seed'] for r in plan['repeats'][:3]]
        assert len(set(seeds))==3 and [r['repeat'] for r in plan['repeats'][:3]]==[0,1,2]
        assert prep['fresh_data_batches']==162 and doc['parents']==[]
        meta=read(dep.with_name('kernel-metadata.json'))
        assert meta['enable_gpu'] is True and meta['enable_tpu'] is False and meta['is_private'] is True and meta['machine_shape']=='NvidiaTeslaT4'
        assert meta['dataset_sources']==[prior['dataset']['ref']] and not meta['kernel_sources'] and not meta['competition_sources']
        assert doc['original_payload']==prior['original_payload'] and not prep['raw_human_uploaded'] and not prep['new_filtered_targets_in_overlays']
    result=dict(schema='independent_concrete_fixed_half_K3_R3_packet_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),deployment=pin(dep),same_half_R1_deployment=pin(BASE/'work/k3_rank_one_half_n1/arminarabi/t11-rank-one-80bee3be0308/deployment.json'),all_actual_overlay_bytes_independently_reconstructed=True,same_candidate_evidence_and_plan_bytes=True,all_physiological_and_input_routing_worker_bytes_identical_to_measured_R1=True,strict_new_R3_validator_and_repeat_entry_only=True,all540_images=True,repeat_ids=[0,1,2],master_seeds=seeds,fresh_DATA_batches=162,paired_data_paths=3240,private_same_owner_v1_only=True,old_models_or_guards_not_edited=True,no_fit_or_api=True,accepted=False)
    target=IND/'concrete_K3_half_R3_packet_review_01.json'
    with target.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='passed',review=pin(target))))
if __name__=='__main__':main()
