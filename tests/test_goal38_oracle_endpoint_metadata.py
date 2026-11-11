import json

import pytest

from tools.protected_kinetic_api import bind, read
from tools.repair_goal38_oracle_endpoint_metadata import TASKS, repair


def make_bank(root, task="3class", change=None):
    archive = root / "verified_01"
    archive.mkdir()
    count, _ = TASKS[task]
    original = []
    candidates = []
    for index in range(count):
        slot = index % 20
        physical_path = dict(ref="owner/original", version=1, batch=index // 20, slot=slot, seed=1234)
        identity = dict(index=index, source_id=f"image-{index}", label=index % int(task[0]), noise_level=92,
                        split="test_noisy", repeat=0, native_seed=1234, slot=slot)
        original.append(dict(**identity, task=task, physical_native_path=physical_path, choice=0))
        candidates.append(dict(**identity, paired_baseline_native_path=physical_path, choice=1,
                               image_specific_oracle_input=True, comparison_descriptive_only=True,
                               eligible_as_final_model=False))
    if change:
        candidates[0].update(change)
    candidate = archive / "candidate_endpoints.jsonl"
    protected = archive / "protected_R0_endpoints.jsonl"
    for path, rows in ((candidate, candidates), (protected, original)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    bank = archive / "comparison.json"
    bank.write_text(json.dumps(dict(schema=f"verified_goal38_K{task[0]}_image_oracle_R0_v1", task=task,
                                    status="verified", terminal_status="COMPLETE", native_data_paths=count,
                                    paired_protected_paths=count, target_informed_same_cohort_diagnostic=True,
                                    eligible_as_final_model=False, new_human_fits=0, preparation={"example": True},
                                    candidate_endpoint=bind(candidate), protected_endpoint=bind(protected))),
                    encoding="utf-8")
    return bank, candidate, protected


@pytest.mark.parametrize("task", ("3class", "4class"))
def test_repair_only_adds_task_and_preserves_all_historical_bytes(tmp_path, task):
    original_paths = make_bank(tmp_path, task=task)
    snapshot = {path: path.read_bytes() for path in original_paths}
    old_bank, old_candidates, _ = original_paths
    output = tmp_path / "metadata_repair_01"

    proof = repair(old_bank, bind(old_bank)["sha256"], output)

    assert all(path.read_bytes() == data for path, data in snapshot.items())
    derivative = read(proof["bank"]["path"])
    old = read(old_bank)
    assert derivative["protected_endpoint"] == old["protected_endpoint"]
    assert {k: v for k, v in derivative.items()
            if k not in ("candidate_endpoint", "candidate_endpoint_metadata_repair")} == {
                k: v for k, v in old.items() if k != "candidate_endpoint"
            }
    original = [json.loads(line) for line in old_candidates.read_text(encoding="utf-8").splitlines()]
    repaired = [json.loads(line) for line in (output / "candidate_endpoints.jsonl").read_text(encoding="utf-8").splitlines()]
    assert repaired == [{**row, "task": task} for row in original]
    receipt = read(proof["receipt"]["path"])
    assert receipt["status"] == "repaired_metadata_only"
    assert receipt["fields_added"] == ["task"]
    assert receipt["original_bank"] == bind(old_bank)
    assert receipt["repaired_bank"] == proof["bank"]
    with pytest.raises(FileExistsError):
        repair(old_bank, bind(old_bank)["sha256"], output)
    assert bind(output / "comparison.json") == proof["bank"]


@pytest.mark.parametrize("change, message", [
    ({"task": "4class"}, "missing task tag"),
    ({"source_id": "different-image"}, "identity differs"),
    ({"paired_baseline_native_path": {"version": 2}}, "identity differs"),
    ({"index": 1}, "duplicated oracle"),
])
def test_repair_rejects_unproven_candidate_identity(tmp_path, change, message):
    old_bank, _, _ = make_bank(tmp_path, change=change)
    output = tmp_path / "metadata_repair_01"
    with pytest.raises(ValueError, match=message):
        repair(old_bank, bind(old_bank)["sha256"], output)
    assert not output.exists()


def test_repair_rejects_unsealed_bank_or_candidate(tmp_path):
    bank, candidate, _ = make_bank(tmp_path)
    output = tmp_path / "metadata_repair_01"
    digest = bind(bank)["sha256"]
    with pytest.raises(ValueError, match="SHA256 differs"):
        repair(bank, "0" * 64, output)
    candidate.write_bytes(candidate.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256 differs"):
        repair(bank, digest, output)
    assert not output.exists()
