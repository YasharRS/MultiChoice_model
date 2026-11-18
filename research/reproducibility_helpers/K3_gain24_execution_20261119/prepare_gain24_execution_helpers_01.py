"""Prepare fresh exact watcher/finalizer and a once-only submitter; no API."""
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P=Path(__file__).resolve().parent
OLD=B/'work/K3_half_timing_native_preparation_01'
def write(path,source):
    compile(source,str(path),'exec')
    with Path(path).open('x',encoding='utf8',newline='\n') as f:f.write(source)
def main():
    source=(R/'tools/watch_fixed_half_head_timing.py').read_text(encoding='utf8')
    source=source.replace('fixed_half_K3_timing_native_request_v1','fixed_half_K3_gain24_native_request_v1').replace('fixed_half_timing_backup_observer_v1','fixed_half_gain24_backup_observer_v1')
    # Sparse publication queries on the new job; terminal full backup is unchanged.
    old='                watch = deploy.observe(deployment)';assert source.count(old)==1
    source=source.replace(old,'                watch = sparse_observe(deployment)',1)
    marker='def observe_until_terminal(deployment, output):'
    wrapper='''def sparse_observe(deployment):
    from types import SimpleNamespace
    doc=json.loads(Path(deployment).read_bytes());job=doc["job"];version=deploy.exact_version(doc)
    with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
        status=deploy.kaggle.status_request(client,job,version)
    if status["status"]!="QUEUED":return deploy.observe(deployment)
    path=Path(deployment).with_name("watch.json");previous=json.loads(path.read_bytes()) if path.exists() else {}
    if previous and (previous["ref"]!=job["kernel_slug"] or previous["version"]!=version):raise ValueError("Foreign previous watch")
    watch=dict(previous,ref=job["kernel_slug"],version=version,task=doc["task"],status="QUEUED",checked_at=status["checked_at"],
        inventory=previous.get("inventory",str(Path(deployment).parent/"artifact_inventory"/(job["job"]+".json"))),
        available_files=previous.get("available_files"),downloaded_files=previous.get("downloaded_files"),backup_complete=False,
        observation_mode="exact_status_only_while_queued",last_published_inventory_retained=True)
    deploy.kaggle.write_json(path,watch);return watch


'''
    assert source.count(marker)==1;source=source.replace(marker,wrapper+marker,1)
    old='            time.sleep(60)\n        state.update(status="operational_wait_ended"'
    assert source.count(old)==1;source=source.replace(old,'            time.sleep(180 if watch["status"]=="QUEUED" else 300)\n        state.update(status="operational_wait_ended"',1)
    write(R/'tools/watch_shared_half_gain24.py',source)
    source=(R/'tools/finalize_fixed_half_head_timing.py').read_text(encoding='utf8')
    for old,new in [('exact_fixed_half_timing_postprocessing_registration_v1','exact_shared_half_gain24_postprocessing_registration_v1'),
        ('fixed_half_timing_terminal_CPU_runtime_v1','shared_gain24_terminal_CPU_runtime_v1'),
        ('collect_fixed_half_head_timing.py','collect_shared_half_gain24.py'),
        ('fixed_half_K3_timing_verified_native_bank_v1','fixed_half_K3_gain24_verified_native_bank_v1'),
        ('timing_collector_scope.json','gain24_collector_scope.json'),
        ('exact_fixed_half_timing_terminal_completion_v1','exact_shared_half_gain24_terminal_completion_v1')]:
        assert old in source;source=source.replace(old,new)
    write(R/'tools/finalize_shared_half_gain24.py',source)
    source=(OLD/'submit_YPK_hedge_once_01.py').read_text(encoding='utf8')
    source=source.replace('K3_half_tau24_R1_YPK_01/yasharkhiabanian/t11-half-time-ef1c944f2507','K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b')
    source=source.replace('K3_half_tau24_YPK_dispatch_01','K3_gain24_dispatch_01').replace('explicit_YPK_timing_hedge_dispatch_v1','registered_K3_gain24_dispatch_v1')
    old="            authpath=P/'YPK_queue_hedge_authorization_01.json';auth=read(authpath)\n            assert auth['exact_account']=='yasharkhiabanian' and auth['permitted_additional_submissions']==1 and auth['predecessor_cancel_required'] is False"
    new="            authpath=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart/research/K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json');auth=read(authpath)\n            assert pin(authpath)['sha256']=='de1d80ce1923d6ce7ab4b731ee26cb14318780d86c7234e516a24da595f6bba1' and auth['preferred_owner']=='yasharkhiabanian'"
    assert source.count(old)==1;source=source.replace(old,new,1)
    source=source.replace('K3_half_timing_YPK_packet_review_01.json','K3_gain24_packet_review_01.json')
    source=source.replace('fresh_hedge_admission_01.json','fresh_gain24_admission_01.json').replace('YPK_exact_private_queue_hedge_live_admission_v1','K3_gain24_exact_private_live_admission_v1')
    source=source.replace('user_authorized_extra_same_seed_job=pin(authpath),previous_cancel_required=False,','registered_new_strength_intervention=pin(authpath),no_active_or_ambiguous_same_request=True,')
    source=source.replace('queued_previous_status_unknown_and_preserved=True,statistical_repeats_added_by_duplicate=0,','previous_tau20_tau24_job_COMPLETE_and_preserved=True,reference_replays_not_extra_repetitions=True,')
    source=source.replace("and server.enable_gpu and server.is_private and server.machine_shape", "and server.enable_gpu and server.enable_tpu is False and server.is_private and server.machine_shape")
    source=source.replace("version_number=1,source_fingerprint=official_fp,is_private=True,enable_gpu=True,machine_shape=", "version_number=1,source_fingerprint=official_fp,is_private=True,enable_gpu=True,enable_tpu=False,machine_shape=")
    source=source.replace('explicit_queue_hedge=pin(authpath),duplicate_outputs_not_extra_repetitions=True','registered_strength_proposal=pin(authpath),reference_replays_not_extra_repetitions=True')
    write(P/'submit_registered_gain24_once_01.py',source)
    print(json.dumps(dict(status='execution_helpers_prepared_no_API',submitter=str(P/'submit_registered_gain24_once_01.py'))))
if __name__=='__main__':main()
