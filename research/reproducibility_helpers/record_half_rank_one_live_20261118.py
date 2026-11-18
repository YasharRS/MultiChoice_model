"""Record the one submitted half-amplitude study and its unique local handles."""
from datetime import datetime, timezone
import hashlib,json
from pathlib import Path
import shutil

BASE=Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
REPO=Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
OUT=BASE/"output/filtered_wang_fit_20261118_01"
IND=BASE/"output/filtered_wang_fit_20261118_01_independent"
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
def fresh(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")

def main():
    dep=BASE/"work/k3_rank_one_half_n1/arminarabi/t11-rank-one-80bee3be0308/deployment.json"
    doc=read(dep);official=dep.with_name("official_start_attestation.json")
    obs=OUT/"shared_K3_rank_one_half_observer_01/controller.json"
    final=OUT/"shared_K3_rank_one_half_finalizer_01/finalizer.json"
    assert doc["source_fingerprint"]==read(official)["source_fingerprint"]=="04829caec02c2a8e325693c31548e72e046fcb964dce4fc3aa5e995178084124"
    assert doc["submission"]["version_number"]==1 and doc["submission"]["status"]=="RUNNING"
    assert read(obs)["pid"]==14856 and read(final)["pid"]==22820
    now=datetime.now(timezone.utc).isoformat()
    live=dict(schema="fixed_half_rank_one_live_exact_native_execution_v1",recorded_at=now,
        ref=doc["job"]["kernel_slug"],version=1,official_submitted_at=doc["submission"]["submitted_at"],
        status_at_submission="RUNNING",status_is_not_native_progress_or_GPU_utilization=True,
        deployment=pin(dep),prospective_registration=pin(REPO/"research/SHARED_K3_HALF_NATIVE_EXECUTION_20261118.json"),
        independent_prelaunch_review=pin(IND/"actual_shared_K3_half_R1_concrete_prelaunch_01_review.json"),
        official_private_source_attestation=pin(official),fresh_private_input_quota_preflight=pin(dep.with_name("operational_preflight_01.json")),
        auto_collection_plan=pin(IND/"half_rank_one_preparation_01/auto_collection_plan_01.json"),
        focused_tests=pin(IND/"half_rank_one_preparation_01/focused_tests_01.json"),
        prior_full_amplitude_result=pin(REPO/"research/SHARED_K3_RANK_ONE_R1_REVIEW_20261118.json"),
        hypothesis="Test overshoot by halving the SAME frozen shared rank-one correction; no new direction or training",
        amplitude=.5,new_native_jobs_submitted=1,actual_scientific_repetitions_requested=1,
        actual_images_per_arm=540,fresh_DATA_batches=54,nominal_control_batches=4,parents=[],cache_paths=0,
        candidate_formula="W0+0.5 a b^T before ReLU; fixed visual-TRAIN scale/contrast and one exp(u) post-scaling",
        frozen_SNN_RFF_circuit_clock_decoder_preserved=True,raw_human_or_filtered_target_uploads=0,
        conservative_GPU_seconds_quote=7200,quote_is_not_actual_charge=True,
        forecast_output_bytes=55050240,source_files_frozen_while_running=True,
        observer=dict(pid=14856,unified_exec_session=17373,state=str(obs),source="shared exact private-v1 backup only"),
        finalizer=dict(pid=22820,unified_exec_session=36469,state=str(final),source="COMPLETE-only full frozen backup then unchanged half-aware collector; no extra API"),
        portal=dict(pid=5076,unified_exec_session=23330,url="http://127.0.0.1:8766/?view=live",
            configuration=pin(OUT/"local_observer_portal_configuration_02.json"),baseline=pin(OUT/"portal_baseline_for_half_02.json"),
            cache=str(OUT/"portal_observer_02/portal_live.json"),extra_API_calls=0),
        pending_W0_parallel_work=dict(scope="One source-grouped shared Car-Cow human-residual feature direction; no GPU job or promotion yet",
            localization=pin(IND/"W0_choice_bias_diagnostic_01/report.json")),
        acceptance_relaxed=False,accepted=False,goal_achieved=False)
    target=REPO/"research/SHARED_K3_HALF_NATIVE_LIVE_20261118.json";fresh(target,live)
    before=OUT/"state_before_half_live_01";before.mkdir(exist_ok=False)
    for name in ("FILTERED_NATIVE_WANG_EXECUTION_20261118.json","FILTERED_NATIVE_CONTINUATION_20261118.json"):
        p=REPO/"research"/name;shutil.copyfile(p,before/name);value=read(p)
        value["previous_stage_before_half_live"]=value.get("current_stage")
        value.update(current_stage="K3 fixed half-amplitude native R1 running; W0 localized feature-direction diagnostic in parallel",
            updated_at=now,shared_K3_rank_one_independent_result=pin(REPO/"research/SHARED_K3_RANK_ONE_R1_REVIEW_20261118.json"),
            half_rank_one_live_execution=pin(target),active_controllers=[live["observer"],live["finalizer"]],
            remote_running_jobs=[dict(ref=live["ref"],version=1,status="RUNNING",checked_at=doc["submission"]["checked_at"],deployment=pin(dep))],
            accepted=False,project_active=True)
        value["next_actions"]=[
            "Follow only observer14856/session17373 and finalizer22820/session36469; revalidate commands/handles before recovery. Never duplicate this active exact job.",
            "Half study: preserve every output, inspect fresh exact-version CUDA/dual-device telemetry and gates; complete full540-image paired R1, then independently score all five guards and HH. No fit or utilization claim from RUNNING.",
            "W0: source-grouped bounded human-relative Car-Cow feature direction using all720 fixed stimuli. Zero desired transfer does not discard observations; numerical fitting is only a proposal diagnostic. No blanket class gain or new native job without qualified evidence and independent prelaunch review.",
            "Do not auto-dispatch regenerated old-axis R3 requests or call joint LP a GP result. Real constrained GP remains available; formal plateau is1, not2. Confidence stays outside current cost and final R10/zero-DATA controls remain required."]
        tmp=p.with_name(p.name+".half-live.tmp");tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8");tmp.replace(p)
    with (REPO/"research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt").open("a",encoding="utf8") as f:
        f.write("\n"+now+" — Independently audited shared connector result and single targeted half-amplitude native run\n")
        f.write("Full-amplitudeR1 all331files/rawchecks/manualtargetscores reproduced: J1.389133to1.231451(-11.35%), accuracy11.3128to10.0287pp,DT42.7500to42.6144ms;JSD/tiesworse(9to11). Overall correct277to275while human-relative MAE improves; do not confuse fit with classifier accuracy. Of41changed outcomes9newties/7resolved;6newtiescow. No qualifiedR3/HH/acceptance.\n")
        f.write("Prospectiveonehalfλ=.5control independently reconstructed exactW/evidence/domain and approved19overlays,11focusedtests. Fresharmin108000squota/private9,443,221-bytefullreadback passed. Submittedonce12:36:29UTC;serverexactprivatev1RUNNING12:36:34,sourceFP04829cae...,twoT4request. Gates/compilation telemetry is not main simulation or efficient GPU use. Uniqueobserver14856/finalizer22820live;portal5076reads4exactjobs withoutnewAPIpolling. No duplicateGPUretry or rawhumans/targets upload. Prior recommended printKeyError repaired only in futureoptionaldisplay.\n")
        f.write("W0matched-image diagnosis distinguishes earlyCar-Cow andmissinghardCup/Pearalternatives. Car92alreadyoveraccurate; globalCarboostunsupported. Oneboundedsharedfeature-direction CPUproposal proceeds separately withsource-groupstability andall720retained; no newW0nativejob/promotions yet. Allcosts/closedbranches retained.\n")
    print(json.dumps(dict(live_record=pin(target),observer_pid=14856,finalizer_pid=22820,portal_pid=5076,accepted=False)))

if __name__=="__main__":main()
