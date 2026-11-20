"""Read-only bounded inventory for the chat study publication."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ["conv3_noise_specific_test_20261120_01", "conv3_pool_behavior_20261120_01",
         "human_choice_conv3_20261120_01", "noise_group_competition_20261120_01",
         "pure_choice_reselection_20261120_01", "pure_softmax_choice_20261120_01",
         "weighted_bias_ablation_20261120_01", "weighted_input_behavior_20261120_01",
         "poisson_input_comparison_20261120_01", "sidechat_selective_neuron_lists_20261120_01"]


def main():
    summaries, arrays, csv_headers = [], [], []
    for name in NAMES:
        folder = ROOT/"output"/name
        paths = [p for p in folder.rglob("*") if p.is_file()]
        summaries.append(dict(kind="results", folder=name, files=len(paths), bytes=sum(p.stat().st_size for p in paths),
            largest=[dict(file=p.relative_to(folder).as_posix(), bytes=p.stat().st_size) for p in sorted(paths,key=lambda p:p.stat().st_size,reverse=True)[:3]],
            root_files=[p.name for p in folder.iterdir() if p.is_file()]))
        scripts = ROOT/"work"/name
        if scripts.is_dir():
            summaries.append(dict(kind="code", folder=name, scripts=[p.name for p in scripts.iterdir() if p.suffix==".py" and p.is_file()]))
        for path in paths:
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as z:
                    arrays.append(dict(file=path.relative_to(ROOT).as_posix(), keys={key:dict(shape=list(z[key].shape),dtype=str(z[key].dtype)) for key in z.files}))
            if path.suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as f:
                    csv_headers.append(dict(file=path.relative_to(ROOT).as_posix(), columns=next(csv.reader(f), [])))
    selected = ROOT/"saved_results/conv3_poisson_only_20261120_01"
    diag = ROOT/"saved_results/conv3_poisson_readout_diagnosis_20261120_01"
    for folder in (selected, diag):
        paths=[p for p in folder.rglob("*") if p.is_file()]
        summaries.append(dict(kind="decisions",folder=folder.relative_to(ROOT).as_posix(),files=len(paths),bytes=sum(p.stat().st_size for p in paths)))
    caches=[]
    for task in ("3class", "4class"):
        path=ROOT/"work/joint_conv3_wang_20261114_v3"/f"conv3_first_bin_{task}.npz"
        with np.load(path,allow_pickle=False) as z:
            caches.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, keys={key:dict(shape=list(z[key].shape),dtype=str(z[key].dtype)) for key in z.files}))
    result=dict(summaries=summaries,npz_schema=arrays,csv_headers=csv_headers,caches=caches)
    (HERE/"source_inventory.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(summaries=summaries,caches=caches,npz_count=len(arrays),csv_count=len(csv_headers)),ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
