"""Preserve the completed native result and pending, nonduplicated migration.

Bookkeeping only: no API, numerical fitting, source mutation or submission.
"""
import hashlib
import re
import json
from datetime import datetime, timezone
from pathlib import Path

B = Path(r"C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project")
R = Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart")
O = B / "output/filtered_wang_fit_20261118_01"
I = B / "output/filtered_wang_fit_20261118_01_independent"
P = B / "work/K3_half_timing_native_preparation_01"
D = B / "work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec"
M = B / "work/K3_half_tau24_R1_hmohammadi03_01/hmohammadi03/t11-half-time-4050badac219"


def pin(p):
    p = Path(p).resolve()
    data = p.read_bytes()
    return dict(path=str(p), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def read(p):
    return json.loads(Path(p).read_bytes())


def put(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return pin(p)


def replace_record(p, value):
    # Preserve the complete previous authority record before this stage update.
    p = Path(p)
    backup = reviews / (p.name + ".before_stage_update.json")
    backup.write_bytes(p.read_bytes())
    temporary = p.with_name(p.name + ".timing_stage_01.tmp")
    put(temporary, value)
    temporary.replace(p)


if __name__ == "__main__":
    now = datetime.now(timezone.utc).isoformat()
    tools = sorted(R.glob("tools/*fixed_half_head_timing*.py"))
    assert len(tools) == 7
    frozen = {str(p): pin(p) for p in tools}
    w0path = O / "W0_post_bottleneck_GP_independent_review_01/report.json"
    w0 = read(w0path)
    assert w0["status"] == "passed" and w0["J_reduction_percent"] == 0
    assert w0["failed_guards"] == ["max_response_bias"]
    assert w0["all_402_files_rehashed"] and w0["plateau_rounds"] == 3
    migration = read(I / "K3_half_timing_migration_packet_review_01.json")
    assert migration["live_submission_not_admitted"]
    assert migration["source_and_evidence_byte_equal_to_initial_packet"]
    assert pin(M / "deployment.json")["sha256"] == migration["deployment"]["sha256"]
    assert pin(D / "deployment.json")["sha256"] == "574ca126651bc7b52e430cf87cfe6927dc8283ca00bd1fad15f9287ef738c57f"

    reviews = R / "research/reviews/timing_native_execution_20261118_02"
    helpers = R / "research/reproducibility_helpers/timing_native_execution_20261118_02"
    assert not reviews.exists() and not helpers.exists(), "Never overwrite a sealed stage"
    reviews.mkdir(parents=True)
    helpers.mkdir(parents=True)
    manifest = []

    def preserve(source, destination):
        source = Path(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        assert re.search(rb"\x4bGAT_[0-9a-fA-F]{24,}", data) is None and b"\"api_token\":" not in data
        assert len(data) < 1_000_000, "Large payloads remain local with hashes"
        with destination.open("xb") as f:
            f.write(data)
        assert destination.read_bytes() == data
        manifest.append(dict(original=pin(source), git_path=destination.relative_to(R).as_posix()))

    for source in sorted(P.glob("*")):
        if source.is_file() and source.suffix in (".py", ".json", ".log"):
            # Production tools are preserved in their real tools/ locations.
            if source.name in {p.name for p in tools}:
                continue
            preserve(source, helpers / source.name)
    preserve(P / "CPU_fixture_source_01/sized_kinetic_validation.py", helpers / "CPU_fixture_source_01/sized_kinetic_validation.py")
    for name in (
        "review_actual_W0_post_bottleneck_GP_R1_01.py",
        "W0_post_bottleneck_actual_review_registration_01.json",
        "review_K3_half_timing_packet_01.py",
        "review_K3_half_timing_migration_packet_01.py",
        "serve_reviewed_native_portal_02.py",
    ):
        preserve(I / name, helpers / ("independent_" + name))
    records = [
        w0path,
        O / "W0_post_bottleneck_GP_independent_review_01_operational_01/runtime.json",
        O / "W0_post_bottleneck_GP_finalizer_01/completion_record.json",
        O / "W0_post_bottleneck_GP_finalizer_01/native_review_01/verified_bank.json",
        O / "W0_post_bottleneck_GP_finalizer_01/native_review_01/cost_ledger.json",
        O / "W0_post_bottleneck_GP_finalizer_01/advance_01/advance.json",
        I / "K3_half_timing_packet_review_01.json",
        I / "K3_half_timing_migration_packet_review_01.json",
        O / "K3_half_tau24_CPU_fixture_01/technical_receipt.json",
        O / "K3_half_tau24_CPU_fixture_01/report.json",
        O / "K3_half_tau24_CPU_fixture_01_operational_01/runtime.json",
        O / "K3_half_tau24_finalization_plan_01.json",
        O / "K3_half_tau24_expected_request_01.json",
        O / "K3_half_tau24_observer_01/controller.json",
        O / "K3_half_tau24_observer_01/controller_before_queue_aware_recovery_01.json",
        O / "K3_half_tau24_observer_01/controller_before_queue_aware_recovery_02.json",
        O / "K3_half_tau24_finalizer_01/runtime.json",
        O / "API_coordination/gate.json",
        O / "portal_baseline_timing_migration_06.json",
        O / "local_observer_portal_configuration_07.json",
        O / "portal_timing_preflight_snapshot_01.json",
        D / "official_start_attestation.json",
        D / "fresh_account_admission_01.json",
        D / "fresh_account_admission_03.json",
        D / "cancel_identifier_intake_01.json",
        D / "timing_preparation_proof.json",
        M / "timing_preparation_proof.json",
        M / "local_preparation.json",
        O / "preferred_private_inputs_migration_hmohammadi03_cached_01/3class.json",
    ]
    for number, source in enumerate(records, 1):
        preserve(source, reviews / (f"{number:02d}_" + source.parent.name + "_" + source.name))
    for source in tools:
        manifest.append(dict(original=pin(source), git_path=source.relative_to(R).as_posix(), bound_live_source_unchanged=True))

    readback_intake = dict(
        status="handle_missing_process_absent_no_verified_result_file",
        unified_exec_session=34444,
        checked_at=now,
        check="write_stdin unknown handle; exact host CIM command search found no verify_existing_hmo_K3_input_01 process; expected result absent",
        API_effects="Read-only request; no remote mutation or submission; no outcome/hash success inferred",
        retry="Only after shared server cooldown; revalidate exact same pre-existing private source before migration admission",
    )
    put(reviews / "HMO_readback_missing_terminal_handle_01.json", readback_intake)
    cost_index = dict(
        schema="timing_stage_measured_cost_index_v1", created_at=now,
        native_W0_device_seconds=w0["native_device_seconds"],
        native_W0_cost_source=pin(O / "W0_post_bottleneck_GP_finalizer_01/native_review_01/cost_ledger.json"),
        authoritative_billed_wall_seconds=None,
        measured_CPU_intervals=[
            dict(scope="W0 independent scalar/provenance review", seconds=w0["review_CPU_seconds"], source=pin(w0path)),
            dict(scope="K3 actual five-case CPU control", seconds=11.875, source=pin(O / "K3_half_tau24_CPU_fixture_01/technical_receipt.json")),
            dict(scope="K3 concrete initial packet review", seconds=read(I / "K3_half_timing_packet_review_01.json")["process_CPU_seconds"], source=pin(I / "K3_half_timing_packet_review_01.json")),
            dict(scope="HMO identical packet review", seconds=migration["process_CPU_seconds"], source=pin(I / "K3_half_timing_migration_packet_review_01.json")),
        ],
        other_bootstrap_test_bookkeeping_process_seconds="Not completely measured; never imputed as zero",
        all_prior_costs_retained=True,
        prior_history=pin(O / "W0_post_bottleneck_GP_finalizer_01/advance_01/history.json"),
        K3_queued_cost="Unknown; no DATA/GPU utilization proof yet; never imputed as zero",
    )
    costpin = put(reviews / "measured_cost_index.json", cost_index)
    manifestpin = put(reviews / "preservation_manifest.json", dict(schema="exact_byte_stage_preservation_v1", created_at=now, files=manifest, costs=costpin, large_payloads="Preserved at original local paths; no notebooks/tensors/raw human rows committed"))
    w0seal = dict(
        schema="actual_W0_post_bottleneck_GP_result_seal_v1", created_at=now,
        ref="aahm18766/w0-intrinsic-c358f4261792", version=1, status="COMPLETE_preserved_reviewed",
        independent_review=pin(w0path), records=w0["records"],
        J_reduction_percent=0, all_five_guards=False, failed_guards=w0["failed_guards"],
        HH_pass=False, plateau_rounds=3, raw_auditor_reused_unchanged=True,
        files=402, bytes=44699001, DATA_paths=1440, DATA_proofs=72, controls=4,
        charged_costs=costpin, preservation=manifestpin,
        next_step="Failure-directed bottleneck review; generated next request preserved and NOT submitted. No automatic unchanged BO loop.",
        accepted=False, final_identity_locked=False,
    )
    w0sealpin = put(R / "research/W0_POST_BOTTLENECK_GP_RESULT_20261118.json", w0seal)
    migration_state = dict(
        user_requested=True, predecessor_ref="arminarabi/t11-half-time-3506f7696cec",
        preferred_owner="hmohammadi03", prepared_ref="hmohammadi03/t11-half-time-4050badac219",
        prepared_deployment=pin(M / "deployment.json"), packet_review=pin(I / "K3_half_timing_migration_packet_review_01.json"),
        status="prepared_not_submitted_awaiting_exact_predecessor_cancellation_and_admission",
        pending_user_question="Cancel exact old K3 run and confirm, or provide exact Run/View link; previously asked, no reply yet",
        limitation="Official metadata/status have no cancellation session ID; browser runtime initialization failed; never guess IDs",
        quota_snapshot=pin(P / "alternate_account_readiness_01.json"),
        source_fresh_readback=readback_intake,
        no_global_profile_or_credentials_change=True, new_submissions=0,
        gate="Old exact version terminal + all published files preserved, fresh authenticated source/quota/new-ref absence/storage. Respect global HTTP429 cooldown.",
    )
    observer = read(O / "K3_half_tau24_observer_01/controller.json")
    native = dict(
        schema="fixed_half_K3_timing_native_execution_seal_v1", created_at=now,
        question="Same fixed half-head both DATA arms; E tau 20 -> 24 ms only. All 540 images paired R1.",
        submitted_ref="arminarabi/t11-half-time-3506f7696cec", exact_version=1,
        initial_server_attestation=pin(D / "official_start_attestation.json"),
        last_verified_server_status="QUEUED", last_verified_at=read(D / "official_start_attestation.json")["checked_at"],
        current_server_status="Unknown during real HTTP429 cooldown; no fresh Running/GPU/DATA claim",
        GPU_validation_pending=True, behavioral_gain_unmeasured=True,
        bound_sources=list(frozen.values()),
        original_controller_stopped=dict(pid=11272, session=29382, reason="Replaced local queue observer only; remote job not cancelled", terminal_confirmed=True),
        active_observer=dict(pid=observer["pid"], session=4993, state=str(O / "K3_half_tau24_observer_01/controller.json"), source=pin(P / "resume_timing_observer_queue_aware_02.py")),
        active_finalizer=dict(pid=22164, session=95777, state=str(O / "K3_half_tau24_finalizer_01/runtime.json"), registration=pin(O / "K3_half_tau24_finalization_plan_01.json")),
        queue_API_policy="180-second status-only while QUEUED; no new unpublished log/output requests. Real Retry-After respected. Running/terminal full backup unchanged.",
        CPU_fixture=pin(O / "K3_half_tau24_CPU_fixture_01/technical_receipt.json"),
        initial_packet_review=pin(I / "K3_half_timing_packet_review_01.json"),
        migration=migration_state, preservation=manifestpin, costs=costpin,
        head_status="Unqualified research half-head; neutral R3 tie SEM unresolved. No forged lock or promotion.",
        DATA_rasters="Archived DATA has population counts, not per-neuron rasters; actual technical raster anchors retained",
        legacy_private_input="Existing capsule has old aggregates skipped by bootstrap; no new human targets/rows uploaded",
        accepted=False, project_active=True,
    )
    nativepin = put(R / "research/K3_HALF_TIMING_NATIVE_EXECUTION_20261118.json", native)
    current = "W0 GP independently reviewed: J unchanged, response bias worse; not promoted. One K3 20/24ms same-half-head study submitted privatev1, last server QUEUED. HMO identical packet ready but unsubmitted pending exact predecessor cancel and fresh admission. No task accepted."
    active = [native["active_observer"], native["active_finalizer"]]
    terminal = [
        dict(pid=13076, session=76192, terminal=True, exit_code=0, scope="W0 exact final backup 402 files complete; do not restart"),
        dict(pid=24004, session=57253, terminal=True, exit_code=0, scope="W0 verified bank/actual score complete; do not restart"),
        native["original_controller_stopped"],
    ]
    actions = [
        "User requested moving K3 off queue. HMO packet is prepared and independently checked. Reconcile exact old run terminal and full published backup before any HMO submission; pending Cancel confirmation/Run link already asked. No duplicates.",
        "Use same unique queue-aware API observer13536/session4993 and CPU finalizer22164/session95777. Never edit their bound sources. Respect actual shared Retry-After; no API burst or guessed cancellation IDs.",
        "W0 exact current experiment is terminal, fully preserved and independently reviewed: no J gain, worse bias, plateau3 retained. Preserve generated request without launching unchanged negative BO/confirmation. Localize a distinct justified mechanism first.",
        "Keep all prior results/charges, half-head unqualified R3 status and original HH/choice guards. Final identity/full actual R10/true noimage/postlockC1 still required. Goal active and unachieved.",
    ]
    for filename in ("FILTERED_NATIVE_CONTINUATION_20261118.json", "FILTERED_NATIVE_WANG_EXECUTION_20261118.json"):
        path = R / "research" / filename
        record = read(path)
        record["stage_before_timing_execution_seal"] = dict(current_stage=record.get("current_stage"), active_controllers=record.get("active_controllers"), remote_running_jobs=record.get("remote_running_jobs"), next_actions=record.get("next_actions"))
        record["current_stage"] = current
        record["updated_at"] = now
        record["active_controllers"] = active
        record.setdefault("terminal_controllers", []).extend(terminal)
        record["remote_running_jobs"] = []
        record["current_remote_jobs"] = [dict(ref=native["submitted_ref"], version=1, last_status="QUEUED", last_checked_at=native["last_verified_at"], current_status_fresh=False, migration=migration_state["status"])]
        record["current_W0_post_bottleneck_GP_result"] = w0sealpin
        record["K3_half_timing_native_execution"] = nativepin
        record["next_actions"] = actions
        record["accepted"] = False
        record["project_active"] = True
        record["local_portal"] = dict(url="http://127.0.0.1:8766/?view=live", pid=21884, session=57641, source=pin(I / "serve_reviewed_native_portal_02.py"), configuration=pin(O / "local_observer_portal_configuration_07.json"), hot_reload=True, additional_API_polls=0)
        replace_record(path, record)
    changelog = R / "research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt"
    with changelog.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"\n{now} | W0 actual GP result sealed:402 files44,699,001B,1440DATApaths,72DATA+4controls,4168.233741931device-s; independent scalar/provenance replayPASS(.734375CPU-s), unchanged full raw auditor reused. J1.501481676 unchanged, accuracy9.21618pp unchanged, DT43.9049->44.2455ms, JSDslightlybetter,bias6.13952->6.55619ppworse. Notpromoted/HHfailed;plateau3retained. Generatednextrequestpreserved,notlaunched.\n")
        f.write(f"{now} | One targeted K3fixed-half-head E_tau20/24 nativeR1study:11adapter+8contracttests; actual12msCPUfixture5cases+6isolatedreplicasPASS(11.875CPU-s), independent concretepacketPASS. Both540imageDATAarmsgetidenticalevidence, oldanchorsuntouched,54DATA+4nominalcontrols; per-neuronDATA-rastersnotclaimed. arminarabi/t11-half-time-3506f7696cec exactprivatev1submittedonce, officialsource/T4verified;lastserverQUEUED,noGPUDATA/fitclaim. Uniquequeue-awareobserver13536/session4993 replacesconfirmedterminal11272 withoutremotejobchange;CPUfinalizer22164/session95777unchanged. Queueonlystatus180s;serverHTTP429Retry-Afterrespected. Firstlocalqueue-recoveryPath-typefailurepreservedandfixedinnewimmutable02source,nosciencechange.\n")
        f.write(f"{now} | UserrequestsK3queuemigration. HMOhas~8.06hquotasnapshot+existingprivatev1source. Identicalnative/evidence/runtimepacketpreparedandindependentlyreviewed, NOTsubmitted. Onlybinding/requestownerfieldsdiffer; HMObackup-rolecomputeexceptionlocal/authorized,noglobalprofileorcredentialchange. CancelidentifierAPIabsent,UIruntimefailed;pendinguserCancelconfirmation/exactRunlink. Freshsource-readbackhandle34444missing/nohostprocess/noverifiedresult,unknownfailurepreserved;noassumedsuccess,noduplicates. Portal21884/session57641hotreloadsactualreviewedW0completionandpendingK3migrationwithzeroadditionalAPI. Goalactive/unachieved.\n")
    attributes = R / ".gitattributes"
    lines = [
        "tools/*fixed_half_head_timing*.py -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
        "research/W0_POST_BOTTLENECK_GP_RESULT_20261118.json -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
        "research/K3_HALF_TIMING_NATIVE_EXECUTION_20261118.json -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
        "research/reviews/timing_native_execution_20261118_02/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
        "research/reproducibility_helpers/timing_native_execution_20261118_02/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
    ]
    old = attributes.read_text(encoding="utf-8")
    with attributes.open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n# Preserve bytes pinned by the live fixed-half timing execution.\n")
        for line in lines:
            if line not in old:
                f.write(line + "\n")
    assert all(pin(path) == proof for path, proof in frozen.items()), "Live sources changed"
    print(json.dumps(dict(status="sealed_no_API_no_fit_no_submission", preserved_files=len(manifest), W0=w0sealpin, K3=nativepin, live_sources_unchanged=True)))
