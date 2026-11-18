"""Record output recovery and actual R3 results; keep scientific Goal unachieved."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
REPO = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
OUT = BASE / "output/filtered_wang_fit_20261118_01"
IND = BASE / "output/filtered_wang_fit_20261118_01_independent"

def read(path): return json.loads(Path(path).read_bytes())
def pin(path):
    path=Path(path)
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
def fresh(path, value):
    with path.open("x",encoding="utf8") as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")

def main():
    result = REPO / "research/FILTERED_NATIVE_JOINT_R3_RESULTS_20261118.json"
    assert read(result)["global_goal_achieved"] is False
    backup = OUT / "terminal_recovery_state_before_01"
    backup.mkdir(exist_ok=False)
    archive = REPO / "research/reproducibility_helpers/native_terminal_recovery_20261118"
    archive.mkdir(exist_ok=False)
    names = [
        "attest_recorded_K3_preservation_01.py", "finalize_actual_K3_jointLP02_terminal_cpu_01.py",
        "finalize_actual_K3_jointLP02_ingest_only_recovery_02.py", "cpu_terminal_stage_lifecycle_02.py",
        "review_actual_K3_jointLP02_exploratory_intrinsic_R3_02.py", "review_actual_K3_jointLP02_exploratory_intrinsic_R3_03.py",
        "review_actual_K3_exploratory_intrinsic_round_01.py", "review_actual_W0_intrinsic_round_01.py",
        "review_actual_K3_tauI_exploratory_intrinsic_R3_01.py", "review_actual_K3_exploratory_intrinsic_R3_01.py",
        "finalize_actual_W0_jointLP02_terminal_cpu_01.py", "review_actual_W0_jointLP02_intrinsic_R3_01.py",
        "review_actual_W0_jointLP02_intrinsic_R3_02.py", "plot_reviewed_joint_R3_pairs_01.py",
    ]
    copies=[]
    for name in names:
        source=IND/name; target=archive/name;shutil.copyfile(source,target)
        assert pin(source)["sha256"]==pin(target)["sha256"]
        copies.append(dict(original=pin(source),archive=pin(target)))
    for name in ("collect_exact_rank_one_terminal_error_01.py","test_collect_exact_rank_one_terminal_error_01.py"):
        source=IND/"rank_one_failure_review_01"/name;target=archive/name;shutil.copyfile(source,target)
        copies.append(dict(original=pin(source),archive=pin(target)))
    (archive/"RESTORE_LAYOUT.txt").write_text("Exact archival source copies. Execution receipts pin the original local IND paths. Restore these files to that recorded layout before replay; frozen private inputs and earlier provenance remain local. Failed source/review versions are retained intentionally. No raw subject rows or credentials are included.\n",encoding="utf8")
    record=dict(
        schema="native_terminal_output_recovery_and_finalization_v1",recorded_at=datetime.now(timezone.utc).isoformat(),
        joint_R3_results=pin(result),
        K3_full_backup=pin(OUT/"recorded_COMPLETE_preservation_01/preservation_attestation.json"),
        W0_full_backup=pin(IND/"W0_joint_R3_terminal_input_01/preservation_attestation.json"),
        K3_completion=pin(OUT/"K3n3h/3class/cpu_ingest_only_recovery_02/completion_record.json"),
        W0_completion=pin(OUT/"W0n3h/4class/cpu_terminal_finalization_01/completion_record.json"),
        K3_local_guard_failure_preserved=pin(OUT/"K3n3h/3class/cpu_terminal_finalization_01/runtime.json"),
        K3_reviewer_schema_failure_preserved=pin(IND/"K3_joint_R3_review_attempt_02_failure.json"),
        W0_reviewer_path_failure_preserved=pin(IND/"W0_joint_R3_review_attempt_01_failure.json"),
        nested_worker_guard_test=pin(IND/"cpu_terminal_stage_lifecycle_02_fixture_01/test_proof.json"),
        K3_full_review=pin(IND/"actual_K3_jointLP02_exploratory_intrinsic_R3_03_review.json"),
        W0_full_review=pin(IND/"actual_W0_jointLP02_intrinsic_R3_02_review.json"),
        rank_one_measured_ERROR_recovery=pin(OUT/"shared_K3_rank_one_terminal_ERROR_collector_01/terminal_ERROR_recovery_admission.json"),
        rank_one_bank=pin(OUT/"shared_K3_rank_one_terminal_ERROR_collector_01/verified_bank.json"),
        rank_one_terminal_status="ERROR; post-measurement print KeyError, retained honestly",
        rank_one_original_collector_and_all_native_audits_passed=True,
        rank_one_manual_human_score_review_still_separate=True,
        archived_source_copies=copies,
        files_preserved=dict(K3_joint_R3=1248,W0_joint_R3=1042,K3_rank_one=331),
        native_resubmissions=0,remote_jobs_cancelled=0,scientific_source_changes=0,acceptance_relaxations=0,
        original_data_preserved=True,raw_human_or_credential_uploads=0,
        project_active=True,goal_achieved=False,
    )
    seal=REPO/"research/NATIVE_TERMINAL_RECOVERY_REVIEW_20261118.json";fresh(seal,record)
    for name in ("FILTERED_NATIVE_WANG_EXECUTION_20261118.json","FILTERED_NATIVE_CONTINUATION_20261118.json"):
        path=REPO/"research"/name;shutil.copyfile(path,backup/name);doc=read(path)
        doc["previous_current_stage_before_terminal_recovery"]=doc.get("current_stage")
        if "active_controllers" in doc:doc["previous_active_controllers_before_terminal_recovery"]=doc["active_controllers"]
        doc["active_controllers"]=[]
        doc["remote_running_jobs"]=[]
        doc["current_remote_jobs"]=dict(K3_joint="COMPLETE",W0_joint="COMPLETE",K3_rank_one="ERROR_after_completed_measurement")
        doc["current_stage"]="Both full paired R3 banks preserved, ingested and independently reviewed; native connector post-print ERROR recovered for scoring"
        doc["terminal_output_recovery"]=pin(seal);doc["joint_R3_reviewed_results"]=pin(result)
        doc["accepted"]=False;doc["project_active"]=True;doc["updated_at"]=record["recorded_at"]
        doc["next_actions"]=[
            "Finish the separate independent human-score/changed-image audit of the already measured K3 rank-one pair, without another GPU run.",
            "Choose one failure-directed connector confirmation or correction from that audit. Neither joint R3 candidate passes all guards or HH accuracy. Do not automatically dispatch the regenerated old-axis R3 requests.",
            "A genuine constrained GP step remains available after the measured initialization; the joint steps were LP-derived. Plateau counts are 1, not the two-round stopping threshold. Preserve all actual histories and future uncertainty gates.",
            "Keep fixed targets/margins/DT offsets, both K3 references, full R10/final zero-DATA controls and post-lock confidence outstanding. Goal remains active, not achieved.",
        ]
        pending=path.with_name(path.name+".terminal-recovery.tmp")
        pending.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8");pending.replace(path)
    changelog=REPO/"research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt"
    with changelog.open("a",encoding="utf8") as f:
        f.write("\n"+record["recorded_at"]+" — Full exact output recovery and independently decoded joint R3 results\n")
        f.write("K3 all1248 and W0 all1042 output files preserved and fully rehashed. Shared API pacing allowed exact W0 COMPLETE download; no duplicate or new GPU submission. K3 collector succeeded before nested-Python startup-receipt overwrite caused a local post-stage bookkeeping failure. Preserved it, tested immutable per-PID receipts, then ran ingest only; no recollection. Independent reviewer schema/path assumptions were preserved and repaired in new versions, without refitting or scientific acceptance changes.\n")
        f.write("K3 matched R3 J1.419452→1.381553 (-2.67%), accuracy11.5597→11.2511pp, DT42.6275→42.7203ms; same J as previous tauI R3, with worse JSD/ties. W0 matched R3 J1.471312→1.376987 (-6.41%), accuracy9.0310→8.4520pp, DT43.7109→44.1500ms, response bias6.3710→6.8803pp. Neither passes guards/HH. W0 SEM is conditional on3 slot rotations from one masterseed, not independent-seed replication. Exact costs/ancestry retained; authoritative billed wall time remains unknown.\n")
        f.write("Rank-one source ran all54 DATA batches and saved both540-image arms before report['recommended'] print KeyError. All331files preserved. A15-test scoped ERROR-admission adapter retained official ERROR and ran unchanged raw/physical/coverage/scoring audits successfully without GPU retry. Native R1 score bank saved; separate manual score audit and next-step selection remain. No final identity or success claim.\n")
    print(json.dumps(dict(seal=pin(seal),source_copies=len(copies),current_stage="R3 reviewed; rank-one independent score review",accepted=False)))

if __name__=="__main__":main()
