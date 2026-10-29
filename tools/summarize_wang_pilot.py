"""Local scientific description of a fully verified Wang pilot; no remote work."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def exact_uniform_test(counts):
    """Exact multinomial Pearson upper tail, conditional on unique decisions.

    Enumerating count compositions avoids asymptotic chi-square approximations
    with small expected cell counts. Ties/timeouts are excluded explicitly.
    """
    if len(counts) < 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts):
        raise ValueError("Require nonnegative integer counts for at least two pools")
    n, k = sum(counts), len(counts)
    if n == 0:
        return dict(n_unique=0, pearson=None, exact_p=None)
    if n > 100:
        raise ValueError("Exact enumeration is restricted to small pilot samples")
    observed = sum(v*v for v in counts)
    factorials = [math.factorial(i) for i in range(n+1)]
    factor = factorials[n] / (k**n)
    def compositions(total, parts):
        if parts == 1:
            yield (total,)
        else:
            for first in range(total+1):
                for rest in compositions(total-first, parts-1):
                    yield (first,)+rest
    tail = math.fsum(factor / math.prod(factorials[v] for v in values)
                    for values in compositions(n,k) if sum(v*v for v in values) >= observed)
    return dict(n_unique=n, pearson=k*observed/n-n, exact_p=min(1.,tail),
                null="uniform over pools conditional on a unique decision",
                statistic="Pearson; exact multinomial enumeration with inclusive tail")


def wilson(successes, n):
    if not 0 <= successes <= n or n <= 0:
        raise ValueError("Require 0 <= successes <= n and n > 0")
    z, p = 1.959963984540054, successes/n
    den = 1+z*z/n
    mid = (p+z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half),min(1.,mid+half)]


def _artifact(job, name):
    inventory = _read(job["inventory"])
    if _hash(job["inventory"]) != job["inventory_sha256"]:
        raise ValueError("Inventory changed since verification")
    item = next((f for f in inventory["files"] if f["name"] == name),None)
    if item is None:
        return None
    path = Path(item["local_path"])
    if item.get("backup_status") not in ("verified","downloaded") or _hash(path) != item["sha256"]:
        raise ValueError("Artifact integrity changed: "+name)
    return path


def _timing(job):
    pilot = _read(_artifact(job,"wang_outputs/pilot_result.json"))
    times = [case["wall_seconds"] for case in pilot["conditions"]]
    report = _read(_artifact(job,"wang_outputs/report.json"))
    # Controller elapsed time also covers CUDA validation; preserve its original keys.
    result = dict(construction_compile_seconds=pilot["timing"]["construction_compile_seconds"],
                  case_wall_seconds=times, cases_total_seconds=sum(times),
                  case_wall_min_seconds=min(times),case_wall_max_seconds=max(times),
                  controller_timing=report.get("timing",{}),
                  wall_note="case times include extraction, saved files and figures; not GPU kernel-only timing")
    path = _artifact(job,"gpu_telemetry/samples.jsonl")
    if path:
        samples = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        gpus = {}
        for sample in samples:
            for gpu in sample.get("gpus",[]):
                row = gpus.setdefault(str(gpu["index"]),dict(name=gpu["name"],samples=0,peak_utilization_percent=0,
                    peak_memory_used_bytes=0,active_samples=0))
                row["samples"] += 1
                row["active_samples"] += int(gpu["utilization_percent"] > 0)
                row["peak_utilization_percent"] = max(row["peak_utilization_percent"],gpu["utilization_percent"])
                row["peak_memory_used_bytes"] = max(row["peak_memory_used_bytes"],gpu["memory_used_bytes"])
        result["gpu_samples"] = gpus
        result["gpu_note"] = "Sparse sampled telemetry; peaks are observed lower bounds, not continuous profiling."
    return result


def analyze(comparison_path, validation_path):
    comparison, validation = _read(comparison_path),_read(validation_path)
    if comparison.get("schema") != "wang_verified_comparison_v1" or comparison.get("status") != "complete":
        raise ValueError("Only a complete verified comparison can be summarized")
    if validation.get("passed") is not True:
        raise ValueError("Structural validation did not pass")
    result = dict(schema="wang_scientific_pilot_analysis_v1",run_id=comparison["run_id"],
        comparison_sha256=_hash(comparison_path),validation_sha256=_hash(validation_path),jobs=[],
        interpretation=["Twenty replicas per condition form an exploratory pilot, not proof of absence or presence of persistent pool bias.",
            "Structural category permutation tests exchange neuron state and input together; they test implementation equivariance, not the balance of twenty native-noise outcomes.",
            "Conditions share common random numbers. No across-condition independence tests or combined p-values are performed.",
            "Choice fractions retain all twenty trials in denominators. Exact uniformity tests condition explicitly on uniquely decided trials.",
            "Wilson intervals are per-case descriptive 95% intervals, unadjusted for multiple pools/conditions.",
            "Latencies describe unique decisions only, excluding ties/timeouts; they are simulation milliseconds from stimulus onset, not human RT.",
            "No vision inputs, human behavior fitting, or weight training were tested."])
    for job in comparison["jobs"]:
        if job.get("verification_status") != "verified" or job.get("scientific_status") != "complete":
            raise ValueError("A job is not independently verified complete")
        k = job["n_choices"]
        permutation = validation["cases"][str(k)]["category_permutation"]
        if permutation.get("passed") is not True:
            raise ValueError("Category permutation failed")
        row = dict(n_choices=k,conditions_verified=len(job["cases"]),
                   trials_verified=sum(c["summary"]["repetitions"] for c in job["cases"]),
                   category_permutation=permutation,
                   local_model_hash=validation["source_hashes"]["model.py"],
                   timing=_timing(job),favored_rotation=[])
        for case in job["cases"]:
            summary, condition = case["summary"],case["condition"]
            if sum(summary["choice_counts"])+summary["ties"]+summary["timeouts"] != summary["repetitions"]:
                raise ValueError("Outcomes do not partition all replicas")
            details = dict(condition=condition,choice_counts=summary["choice_counts"],
                repetitions=summary["repetitions"],ties=summary["ties"],timeouts=summary["timeouts"],
                neural_latency_ms_quantiles=summary["neural_latency_ms_quantiles"],
                pre_stimulus_crossing_count=summary["pre_stimulus_crossing_count"])
            if condition["kind"] == "favored":
                hits = summary["choice_counts"][condition["favored_pool"]]
                details.update(favored_count=hits,favored_fraction=hits/summary["repetitions"],
                               favored_wilson95=wilson(hits,summary["repetitions"]))
                row["favored_rotation"].append(details)
            else:
                details["conditional_uniformity_test"] = exact_uniform_test(summary["choice_counts"])
                row[condition["kind"]] = details
        result["jobs"].append(row)
    return result


def _figure(analysis, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"savefig.facecolor":"white"})
    fig, axes = plt.subplots(2,3,figsize=(14,7.8),layout="constrained")
    colors = {0.128:"#0072B2",0.256:"#D55E00"}
    for axis_row,job in zip(axes,analysis["jobs"]):
        k,n = job["n_choices"],20
        eq = job["equal"]
        x = np.arange(1,k+1)
        probs = np.array(eq["choice_counts"])/n
        cis = np.array([wilson(v,n) for v in eq["choice_counts"]])
        axis_row[0].bar(x,probs,color="#666666",width=.6)
        axis_row[0].errorbar(x,probs,yerr=np.array([probs-cis[:,0],cis[:,1]-probs]),fmt="none",color="black",capsize=3)
        for idx,value in enumerate(eq["choice_counts"]):
            axis_row[0].text(x[idx],probs[idx]+.035,str(value)+"/20",ha="center",fontsize=9)
        axis_row[0].set(title=f"{k} choices · equal 40 Hz input\n{eq['timeouts']}/20 no decision; {eq['ties']}/20 ties",
                        xlabel="Chosen pool",ylabel="Fraction of all 20 trials",ylim=(0,1.04),xticks=x)
        for coh,color in colors.items():
            rows = [r for r in job["favored_rotation"] if r["condition"]["coherence"] == coh]
            xs = np.array([r["condition"]["favored_pool"]+1 for r in rows],float)
            xs += -.045 if coh == .128 else .045
            ys = np.array([r["favored_fraction"] for r in rows])
            ci = np.array([r["favored_wilson95"] for r in rows])
            axis_row[1].errorbar(xs,ys,yerr=np.array([ys-ci[:,0],ci[:,1]-ys]),fmt="o-",color=color,
                                label=f"c = {coh:.3f}",capsize=3,linewidth=1.5)
            q = np.array([r["neural_latency_ms_quantiles"] for r in rows])
            axis_row[2].errorbar(xs,q[:,1],yerr=np.array([q[:,1]-q[:,0],q[:,2]-q[:,1]]),fmt="o-",
                                color=color,capsize=3,linewidth=1.5,label=f"c = {coh:.3f}")
        axis_row[1].set(title="Favored pool wins · 95% Wilson intervals",xlabel="Favored pool",ylabel="Favored choices / 20",
                        xticks=x,ylim=(0,1.06))
        axis_row[1].axhline(1/k,color="#888888",linestyle=":",linewidth=1)
        axis_row[1].legend(frameon=False,loc="lower right")
        axis_row[2].set(title="Neural latency · median and 10–90% range",xlabel="Favored pool",ylabel="ms from simulated stimulus onset",
                        xticks=x,ylim=(0,2100))
        for axis in axis_row:
            axis.grid(axis="y",alpha=.15)
            axis.set_axisbelow(True)
    fig.suptitle("Full-spiking Wang pilot · independent replicas, shared random streams across conditions",fontsize=14)
    fig.supxlabel("Descriptive pilot: 20 trials per case; neural latency excludes missing decisions and does not represent human RT.",fontsize=10)
    fig.savefig(output/"overview.png",dpi=190)
    fig.savefig(output/"overview.svg")
    plt.close(fig)


def save_analysis(comparison_path, validation_path, output_dir, *, figure=True):
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite an existing analysis")
    analysis = analyze(comparison_path,validation_path)
    output.mkdir(parents=True)
    (output/"analysis.json").write_text(json.dumps(analysis,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines = ["Wang full-spiking pilot — scientific description","",
             "All figures use the prespecified 25 Hz first strict causal crossing and a 50 ms causal rate window.",""]
    for job in analysis["jobs"]:
        eq = job["equal"]
        p = eq["conditional_uniformity_test"]["exact_p"]
        lines += [f"{job['n_choices']} choices: {job['conditions_verified']} cases, {job['trials_verified']} trials verified.",
                  f"Equal input: choices {eq['choice_counts']}; {eq['timeouts']}/20 no decision; exact conditional uniformity p={p:.4f}.",
                  "Category permutation passed with zero maximum state discrepancy."]
        for row in job["favored_rotation"]:
            lo,hi = row["favored_wilson95"]
            median = row["neural_latency_ms_quantiles"][1]
            lines.append(f"c={row['condition']['coherence']:.3f}, pool {row['condition']['favored_pool']+1}: "
                f"{row['favored_count']}/20 favored; Wilson 95% [{lo:.3f}, {hi:.3f}]; median neural latency {median:.1f} ms; "
                f"{row['timeouts']} no decisions.")
        timing = job["timing"]
        lines += [f"Build/compile: {timing['construction_compile_seconds']:.1f} s; cases including saves/figures: "
                  f"{timing['cases_total_seconds']:.1f} s total, {timing['case_wall_min_seconds']:.1f}–{timing['case_wall_max_seconds']:.1f} s/case.",""]
    lines += analysis["interpretation"]
    (output/"report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if figure:
        _figure(analysis,output)
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = save_analysis(args.comparison,args.validation,args.output)
    print(json.dumps({"status":"complete","run_id":result["run_id"],"output":str(args.output)}))
