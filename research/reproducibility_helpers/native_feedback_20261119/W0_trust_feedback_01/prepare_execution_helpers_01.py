"""Keep the reviewed exact-version watcher/lifecycle; bind the new W0 contract."""
import hashlib,json
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P=Path(__file__).resolve().parent
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def replace(source,old,new):
    assert source.count(old)==1,old
    return source.replace(old,new)
def write(p,source):
    compile(source,str(p),'exec')
    with Path(p).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    return pin(p)
def main():
    original=R/'tools/watch_shared_half_gain24.py';source=original.read_text()
    source=replace(source,'request["schema"] != "fixed_half_K3_gain24_native_request_v1"','request["schema"] != "W0_NMDA_shared_gain_feedback_native_requests_v1"')
    source=replace(source,'or request.get("ref") != job["kernel_slug"] or request.get("version_number") != version','or doc["task"] != "4class" or job["account"] != "aahm18766"')
    source=replace(source,'or request.get("accepted") is not False','or doc.get("feedback_next_request") is None')
    source=replace(source,'fixed_half_gain24_backup_observer_v1','W0_native_feedback_backup_observer_v1')
    watcher=write(R/'tools/watch_w0_native_feedback.py',source)
    old=R/'tools/finalize_shared_half_gain24.py';source=old.read_text()
    replacements={
      'exact_shared_half_gain24_postprocessing_registration_v1':'exact_W0_native_feedback_postprocessing_registration_v1',
      'shared_gain24_terminal_CPU_runtime_v1':'W0_native_feedback_terminal_CPU_runtime_v1',
      'exact_shared_half_gain24_terminal_completion_v1':'exact_W0_native_feedback_terminal_completion_v1',
      "str(Path(reg['repo'])/'tools/collect_shared_half_gain24.py')":"str(Path(reg['repo'])/'tools/collect_w0_native_feedback.py')",
      ",'--half-support',reg['half_support']['path']":"",
      "'fixed_half_K3_gain24_verified_native_bank_v1'":"'W0_NMDA_shared_gain_feedback_verified_bank_v1'",
      "'gain24_collector_scope.json'":"'feedback_collection_scope.json'",
      "'native_R1_bank_verified_pending_independent_review'":"'native_R1_bank_scored_pending_independent_review'",
    }
    for oldtext,newtext in replacements.items():source=replace(source,oldtext,newtext)
    finalizer=write(R/'tools/finalize_w0_native_feedback.py',source)
    receipt=dict(schema='W0_native_feedback_reused_lifecycle_source_receipt_v1',watcher_parent=pin(original),watcher=watcher,
        finalizer_parent=pin(old),finalizer=finalizer,scientific_native_sources_unchanged_by_this_helper=True,
        numerical_worker_slot_owned_by_new_collector=True,parent_holds_no_numerical_slot=True,
        no_remote_actions=True)
    with (P/'execution_helpers_receipt_01.json').open('x',encoding='utf8',newline='\n') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()
