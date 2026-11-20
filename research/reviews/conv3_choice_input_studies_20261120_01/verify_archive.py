"""Verify the archive and replay frozen readouts; no network or model training."""
from hashlib import file_digest
from pathlib import Path
import csv
import json
import zipfile
import numpy as np
import study_access as access

ROOT=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as f:return file_digest(f,"sha256").hexdigest()


def corr(a,b):return float(np.corrcoef(a.ravel(),b.ravel())[0,1])


def main():
    manifest=read(ROOT/"archive_manifest.json")
    for item in manifest["files"]:
        path=ROOT/item["path"]
        assert path.is_file() and path.stat().st_size==item["bytes"] and digest(path)==item["sha256"],item["path"]
        assert item["bytes"]<100_000_000
    for item in read(ROOT/"source_mapping.json")["files"]:
        assert digest(ROOT/item["path"])==item["sha256"]
    index=read(ROOT/"study_index.json")
    assert len(index["studies"])==9
    for item in index["studies"]:
        assert (ROOT/item["results"]).is_dir() and (ROOT/item["code"]).is_dir()
    assert not index["individual_human_trials_included"]
    state=read(ROOT/"current_state.json")
    assert state["selected_mode"]=="poisson_only" and not state["Gaussian_enabled"]
    assert not state["direct_Pearson_alternatives_Poisson_tested"] and state["Wang_network_runs_in_this_branch"]==0
    expected={
       "weighted_softmax_zero_bias":(.9253732610979236,.9542858703515181),
       "pure_pearson":(.6573685954656812,.6955702023069837),
       "weighted_pearson_same_support":(.6731649543179878,.7016872375528281),
       "pure_softmax_primary":(.819287130444891,.9679720514464117),
       "pure_softmax_highest_r":(.8706858454304515,.9679720514464117),
       "weighted_bias_joint_CE":(.92467931720416,.9552870696476583)}
    replays=[]
    for ti,task in enumerate(access.TASKS):
        human=access.aggregate_data(task)
        n=540 if ti==0 else 720
        assert human["human_choice_fraction"].shape==(n,3+ti)
        for level in (.68,.74,.80,.86,.92):
            for label in range(3+ti):assert ((human["noise"]==level)&(human["labels"]==label)).sum()==36
        for variant in access.VARIANTS:
            result=access.readout(task,variant)
            raw=corr(result["neural_scores"],human["human_choice_fraction"])
            prob=corr(result["softmax_probability"],human["human_choice_fraction"])
            value=raw if variant in ("pure_pearson","weighted_pearson_same_support") else prob
            assert abs(value-expected[variant][ti])<1e-11,(task,variant,value)
            if variant=="weighted_softmax_zero_bias":
                original=access.load_npz(ROOT/"output/noise_group_competition_20261120_01"/task/"pooled_zero_bias_input.npz")
                np.testing.assert_allclose(result["weighted_first_event_by_bin"],original["weighted_first_event_by_bin"],rtol=0,atol=1e-12)
            replays.append(dict(task=task,variant=variant,raw_input_r=raw,softmax_probability_r=prob,reported_metric_reproduced=True))
        report=read(ROOT/"output/poisson_input_comparison_20261120_01"/task/"report.json")
        z=access.load_npz(ROOT/"output/poisson_input_comparison_20261120_01"/task/"mu0_1_statistics.npz")
        for row in report["summaries"]:
            if row["mu0"]!=1:continue
            prefix=f"M{row['population_size']}_{row['mode']}_"
            assert abs(corr(z[prefix+"mean_softmax_probability"],human["human_choice_fraction"])-row["mean_stochastic_softmax_r"])<1e-12
            assert abs(corr(z[prefix+"leader_probability"],human["human_choice_fraction"])-row["input_leading_frequency_r"])<1e-12
    for path in ROOT.rglob("*.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f:
            header=next(csv.reader(f),[])
        assert not ({x.lower() for x in header}&{"subject_id","participant_id","trial_id","session_id","email"}),str(path)
    for path in ROOT.rglob("*.zip"):
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
    result=dict(status="passed",manifest_sha256=digest(ROOT/"archive_manifest.json"),
        scientific_files_verified=len(manifest["files"]),studies=9,all_images=1260,
        frozen_readout_replays=replays,Poisson_statistics_recomputed=True,
        original_figures_byte_preserved=True,individual_trial_records_included=False,
        new_Wang_runs=0,new_model_fits=0)
    (ROOT/"archive_validation.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status="passed",files=len(manifest["files"]),replays=len(replays),studies=9)),flush=True)


if __name__=="__main__":main()
