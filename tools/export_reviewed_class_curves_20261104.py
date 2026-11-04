"""Display the protected reviewed fits by true class, without any new fit.

Only existing source-held OOF summaries are read. No selection, neural run,
held-target reconstruction, calibration or Goal-state change occurs here.
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "work" / "pooled_human_fit_20261101"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(spec):
    path = Path(spec["path"])
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Changed reviewed input: {path}")
    return path


def check_aggregation(result, k):
    """Scalar replay of every plotted point from original five-fold summaries."""
    folds = result["folds"]
    if len(folds) != 5 or any(f["status"] != "converged" for f in folds):
        raise ValueError("Five valid original source folds required")
    if not result["all_required_folds_valid"] or not result["all_observed_groups_predicted"]:
        raise ValueError("Incomplete endpoint coverage")
    curves = result["oof"]["curves"]
    groups = result["oof"]["condition_groups"]
    if len(curves) != k * 5 or any(f["condition_groups"] != groups for f in folds):
        raise ValueError("Class/noise alignment differs")
    checked = 0
    for i, ((noise, label), curve) in enumerate(zip(groups, curves)):
        if (curve["noise_level"], curve["label"]) != (noise, label):
            raise ValueError("True-class order differs")
        for side in ("human", "model"):
            for endpoint in ("accuracy", "DT", "RT", "C"):
                count_key = "choice" if endpoint == "accuracy" else endpoint
                weights = [f["human_valid_counts"][count_key][i] for f in folds]
                values = [f["curves"][i][side + "_accuracy"] if endpoint == "accuracy"
                          else f["curves"][i][side][endpoint] for f in folds]
                if not all(v is not None and math.isfinite(v) and w > 0 for v, w in zip(values, weights)):
                    raise ValueError("Missing means must never be filled")
                expected = math.fsum(v*w for v, w in zip(values, weights)) / sum(weights)
                observed = curve[side + "_accuracy"] if endpoint == "accuracy" else curve[side][endpoint]
                if not math.isclose(expected, observed, rel_tol=0, abs_tol=1e-12):
                    raise ValueError("Plotted OOF value differs from original fold means")
                checked += 1
        if curve["validation_rows"] != sum(f["human_valid_counts"]["choice"][i] for f in folds):
            raise ValueError("Human row coverage differs")
    return checked


def export(output):
    if output.exists():
        raise FileExistsError("Preserve earlier exports")
    registry_path = ROOT.parent / "work/pooled_human_fit_20261103_v29/incumbent_registry_01.json"
    registry = read(registry_path)
    display_manifest = read(require(registry["source_display_manifest"]))
    reference_path = require(display_manifest["inputs"]["current_reference_R10_comparison_01"])
    reference = read(reference_path)
    seal_path = require(display_manifest["latest_confidence_seal"])
    seal = read(seal_path)
    latest_path = require(seal["comparison"])
    latest = read(latest_path)
    source = reference["tasks"]["4class"]["source"]
    reference_result = source.get("arms", source.get("selected", source))["parametric"]
    results = {"3class": latest["results"]["3class"]["source"]["pipeline"]["selected"],
               "4class": reference_result}
    expected_classes = {"3class": ["cow", "dog", "horse"], "4class": ["car", "cow", "cup", "pear"]}
    count = 0
    for task, result in results.items():
        if reference["tasks"][task]["classes"] != expected_classes[task]:
            raise ValueError("Reviewed class mapping differs")
        if registry["selected"][task] != display_manifest["selected"][task]:
            raise ValueError("Protected display identity differs")
        for key,value in registry["selected"][task]["metrics"].items():
            np.testing.assert_allclose(result["metrics"]["weighted"][key],value,rtol=0,atol=1e-12)
        count += check_aggregation(result, int(task[0]))
        if sum(r["validation_rows"] for r in result["oof"]["curves"]) != {"3class":10800,"4class":14400}[task]:
            raise ValueError("All original observations required")
    limits = {"accuracy": (0,100), "C": (0,100)}
    for key in ("DT", "RT"):
        maximum = max(r[side][key] for result in results.values() for r in result["oof"]["curves"] for side in ("human","model"))
        limits[key] = (0, math.ceil(maximum * 1.10 * 10) / 10)
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    colors = {"human":"#243447", "model":"#00888A"}
    endpoints = ("accuracy","DT","RT","C")
    names = ("Choice accuracy","Mean decisionTimes","Mean reactionTimes","Mean confidence")
    labels = ("Correct responses (%)","Reported time (s)","Reported time (s)","Confidence (0–100)")
    csv_rows = []
    with PdfPages(output / "best_fit_by_class.pdf") as pdf:
        for task, result in results.items():
            k = int(task[0])
            fig, axes = plt.subplots(k, 4, figsize=(15.6, 2.35*k+2.05))
            fig.subplots_adjust(left=.065,right=.985,top=.86,bottom=.185,wspace=.30,hspace=.60)
            fig.suptitle(f"{k}-choice task | best reviewed fit by stimulus class", fontsize=18,y=.975,weight="bold")
            fig.text(.5,.937, f"20 participants · {10800 if k==3 else 14400:,} observations · five source-held folds",ha="center",fontsize=11)
            legend = [Line2D([],[],color=colors["human"],marker="o",lw=2,label="Human"),
                      Line2D([],[],color=colors["model"],marker="s",ls="--",lw=1.8,label="Model"),
                      Line2D([],[],color="#A4ABB3",ls=":",lw=1.2,label="Chance (accuracy only)")]
            fig.legend(handles=legend, loc="upper center",bbox_to_anchor=(.5,.922),ncol=3,frameon=False)
            for row, class_name in enumerate(expected_classes[task]):
                curves = sorted((r for r in result["oof"]["curves"] if r["label"]==row),key=lambda r:r["noise_level"])
                x = np.array([r["noise_level"]*100 for r in curves])
                np.testing.assert_allclose(x,[68,74,80,86,92],rtol=0,atol=1e-12)
                for col,(key,name,ylabel) in enumerate(zip(endpoints,names,labels)):
                    ax = axes[row,col]
                    scale = 100 if key=="accuracy" else 1
                    for side,marker,style in (("human","o","-"),("model","s","--")):
                        values = [r[side+"_accuracy"] if key=="accuracy" else r[side][key] for r in curves]
                        y = np.array(values)*scale
                        if not np.isfinite(y).all() or y.min()<limits[key][0] or y.max()>limits[key][1]:
                            raise ValueError("Axis clips a mean")
                        ax.plot(x,y,color=colors[side],marker=marker,ls=style,lw=2,ms=5)
                        for r,value in zip(curves,y):
                            csv_rows.append(dict(task=task,true_class=class_name,noise_percent=r["noise_level"]*100,
                                endpoint=key,side=side,value=float(value),unit="percent" if key=="accuracy" else "seconds" if key in ("DT","RT") else "0-100",
                                human_condition_rows=r["validation_rows"],model_unique_fraction=r["unique_fraction"]))
                    if key=="accuracy":
                        ax.axhline(100/k,color="#A4ABB3",ls=":",lw=1.2,zorder=0)
                    ax.set(title=f"{class_name.title()} · {name}",xlabel="Gray-pixel noise (%)",ylabel=ylabel,
                           xticks=x,ylim=limits[key],xlim=(66,94))
                    ax.grid(alpha=.18)
                    ax.tick_params(labelsize=9)
            identity = ("K3: human-TRAIN connector/contrast and reporting pipeline; fold-specific heads, native R1."
                        if k==3 else "K4: frozen visual-TRAIN connector and fixed connected reference; actual native R10.")
            notes = [identity,
                "Rows are true stimulus classes. Points are existing held-source means; no new fitting, simulation or model selection.",
                "DT / RT / confidence are calibrated model reports conditional on unique decisions; ties/omissions remain accuracy errors.",
                "Shared y-scales across both tasks. No uncertainty bands. Same-cohort adaptive internal validation; full fit not yet accepted."]
            for i,line in enumerate(notes):
                fig.text(.065,.092-i*.021,line,fontsize=8.8,color="#526171")
            for suffix in ("png","svg"):
                fig.savefig(output/f"{task}_best_fit_by_class.{suffix}",dpi=185,facecolor="white")
            pdf.savefig(fig,facecolor="white")
            plt.close(fig)
    with (output/"class_curves.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    (output/"plot_source.py").write_bytes(Path(__file__).read_bytes())
    record = dict(schema="protected_reviewed_fit_class_curves_display_v1",created_at=datetime.now(timezone.utc).isoformat(),
        status="exported_pending_visual_QA",scope="Existing primary source-held summaries, by true stimulus class",
        protected_identities=registry["selected"],classes=expected_classes,y_limits=limits,
        independent_scalar_fold_point_checks=count,original_human_rows=25200,
        new_fits=0,new_native_paths=0,new_model_selection=False,goal_resumed=False,
        full_human_fit_accepted=False,uncertainty_bands=False,
        inputs={name:dict(path=str(p),sha256=sha(p)) for name,p in
                (("protected_registry",registry_path),("K4_reference",reference_path),
                 ("K3_review_seal",seal_path),("K3_comparison",latest_path))},
        source_sha256=sha(Path(__file__)),files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir()})
    (output/"manifest.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return record


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=export(args.output.resolve())
    print(json.dumps({"output":str(args.output.resolve()),"point_checks":result["independent_scalar_fold_point_checks"],"new_fits":0}))
