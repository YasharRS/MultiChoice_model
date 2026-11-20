"""Validate this aggregate-only archive without private data or neural execution."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re


def check_archive(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    manifest = read("manifest.json")
    for item in manifest["files"]:
        path = folder / item["path"]
        assert path.is_relative_to(folder) and path.is_file(), item["path"]
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == item["sha256"], item["path"]
        assert len(blob) == item["bytes"], item["path"]
        content = blob.decode("utf-8")
        assert not re.search(r"[A-Za-z]:[\\/]", content), item["path"]
    a = read("attribution_aggregates.json")
    c = read("class_noise_aggregates.json")
    t = read("time_horizon_aggregates.json")
    p = read("confidence_point_aggregates.json")
    assert len(c["cells"]) == 70
    assert len({(r["task"], r["class_name"], r["noise_percent"]) for r in c["cells"]}) == 35
    assert {r["horizon_ms"] for r in c["cells"]} == {100, 500}
    close = lambda x, y: math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-11)
    for row in c["cells"]:
        assert row["images"] == 36 and row["participants"] == 20
        q, h = row["input_distribution"], row["human_distribution"]
        assert len(q) == len(h) == (4 if row["task"] == "3class" else 5)
        assert close(sum(q), 1) and close(sum(h), 1)
        assert all(0 <= x <= 1 for x in q + h)
        assert close(sum(min(x, y) for x, y in zip(q, h)), row["choice_distribution_overlap"])
        assert close(1 - .5 * sum(abs(x-y) for x, y in zip(q, h)), row["choice_distribution_overlap"])
        assert close(row["input_correct_count"] / 36, row["input_accuracy"])
        assert close(100 * (row["input_accuracy"] - row["human_accuracy"]), row["accuracy_delta_pp"])
        for stat in row["correlations"].values():
            assert stat["n_images"] == 36
            assert stat["Pearson_r"] is None or -1 <= stat["Pearson_r"] <= 1
            ci = stat["CI95_object_bootstrap"]
            assert ci is None or (-1 <= ci[0] <= ci[1] <= 1)
            assert 0 <= stat["valid_bootstrap_draws"] <= 1000
    for task, images, observations in (("3class", 540, 10785), ("4class", 720, 14324)):
        assert a["tasks"][task]["images"] == images
        assert c["tasks"][task]["observations"] == observations
        assert a["tasks"][task]["human_valid_observations"]["choice"] == observations
        assert a["tasks"][task]["native_RT_prediction_exists"] is False
        assert c["tasks"][task]["input_identity"] == a["tasks"][task]["input_identity"] == t["tasks"][task]["input_identity"]
        horizons = t["tasks"][task]["observed_horizons"]
        assert [v["horizon_ms"] for v in horizons] == list(range(50, 501, 50))
        for horizon in (100, 500):
            rs = [r for r in c["cells"] if r["task"] == task and r["horizon_ms"] == horizon]
            old = next(v for v in horizons if v["horizon_ms"] == horizon)
            assert close(sum(abs(r["accuracy_delta_pp"]) for r in rs)/len(rs), old["accuracy_pattern_MAE_pp"])
            stat = a["tasks"][task]["input_evidence_correlations"][str(horizon)]["true_class_minus_best_rival_over_total"]["accuracy"]
            assert close(stat["Pearson_r"], old["difficulty_Pearson_r"])
        for checks in t["tasks"][task]["pure_refinement_of_same_30_piecewise_constant_bins"].values():
            for row in checks.values():
                assert row["changed_channel_leaders"] == 0
                assert row["max_abs_expected_mean_rate_difference_hz"] < 1e-10
                assert row["max_abs_normalized_margin_difference"] < 1e-12
        for row in t["tasks"][task]["pure_500_to_1000_time_stretch_of_same_evidence"].values():
            assert row["changed_full_stream_channel_leaders"] == 0
            assert row["max_abs_normalized_margin_difference"] < 1e-12
            assert row["native_Wang_response_measured"] is False
    assert close(t["meanings"]["native_Wang_dt_ms"], .1)
    assert a["new_fits"] == c["new_fits"] == t["new_fits"] == 0
    assert a["new_neural_simulations"] == c["new_neural_simulations"] == t["new_neural_simulations"] == 0
    assert a["accepted_final_fit"] is c["accepted_final_fit"] is p["accepted_final_fit"] is False
    assert p["conditional_CV_only"] is True and p["independent_joint_model_validation"] is False
    for name, expected in (("K3_inhibition", 7.7104617604617625), ("K3_hybrid", 6.615752765752765)):
        point = a["existing_K3_interventions"][name]["posthoc_minimum_choice_error_from_existing_scan"]
        assert close(point["choice_MAE_pp"], expected)
        assert point["eligible"] == point["primary_point_fit"] == "True"
        assert a["existing_K3_interventions"][name]["causal_percentage_share_identified"] is False
    forbidden = {"subject_id", "subject_ids", "participant_id", "participant_ids", "trial_id", "source_image_name", "vision_sample_index", "human_rows"}
    def inspect(value):
        if isinstance(value, dict):
            assert not (set(value) & forbidden), set(value) & forbidden
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
    for value in (a, c, t, p):
        inspect(value)
    return {"schema":"aggregate_review_archive_validation_v1", "date":"2026-11-20", "status":"passed",
            "manifest_sha256":hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest(),
            "files_rehashed":len(manifest["files"]), "class_noise_cells":35, "cell_horizon_records":70,
            "tasks_checked":["3class","4class"],
            "checks":["published file hashes and lengths", "no machine-specific absolute paths", "no individual human record keys",
                      "dataset coverage and fixed input identities", "response probabilities and overlap identities",
                      "cross-report means and correlations", "recorded refinement and time-stretch invariants",
                      "R1 point-fit and conditional-calibration scope"],
            "new_neural_simulations":0, "scope":"Validates preserved aggregates and documented numeric relationships; does not rerun native or visual models."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    result = check_archive(folder)
    if args.write:
        (folder / "verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))
