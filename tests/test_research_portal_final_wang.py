from hashlib import sha256
import json

from tools.research_portal_live import registered_activity


def put(path, **value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return {"path": str(path.resolve()), "sha256": sha256(raw).hexdigest()}


def test_portal_r1_requires_exact_version_and_audited_fingerprint(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    run = "final-wang-20261116t123548z"
    work = root.parent / "work" / "kaggle_parallel_vision" / run
    work.mkdir(parents=True)
    name, ref = "wang-final", "account/wang-final-20261116t123548z"
    job = dict(job=name, kernel_slug=ref, account="account", tasks=["3class"],
               operation="Wang_parameter_candidate_R0", raw_human_records_included=False,
               native_plan={"coverage": {"repeat_ids": [0]}})
    manifest = put(work / "jobs_manifest.json", schema="parallel_vision_jobs_v1", run_id=run,
                   round_id="round", stage="final_wang_full_corpus_paired_R0", jobs=[job])
    prep = put(work / "preparation.json", schema="final_wang_candidates_preparation_v1", run_id=run, jobs_manifest=manifest)
    proof = dict(ref=ref, version=1, is_private=True, enable_gpu=True,
                 requested_machine="NvidiaTeslaT4", source_fingerprint="abcdef")
    audit_path = work / "server_submission_validation_01.json"
    audit = put(audit_path, status="verified", jobs_manifest_sha256=manifest["sha256"], jobs=[proof])
    put(work / "final_wang_controller.json", schema="t11_confidence_r10_controller_v1", ref=ref,
        submission_intent=True, expected_version=1, jobs_manifest=manifest, preparation=prep, official_server_audit=audit)
    saved = dict(ref=ref, status="QUEUED", version_number=1, source_fingerprint="abcdef")
    state = work / "deployment.json"
    put(state, run_id=run, jobs_manifest=manifest["path"], jobs={name: saved})
    entry, = registered_activity(root)
    assert entry["saved"]["status"] == "QUEUED"
    assert entry["activity_label"].endswith("R1")
    put(state, run_id=run, jobs_manifest=manifest["path"], jobs={name: dict(saved, source_fingerprint="foreign")})
    assert registered_activity(root) == []
    put(state, run_id=run, jobs_manifest=manifest["path"], jobs={name: saved})
    put(audit_path, status="verified", jobs_manifest_sha256=manifest["sha256"], jobs=[dict(proof, version=2)])
    assert registered_activity(root) == []
