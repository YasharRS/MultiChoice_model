"""Summarize preregistered pooled-mean folds without optimizing any parameter.

The image-uninformative control learns TRAIN response frequencies and arithmetic
means by noise only. Its prediction function receives noise, never true class.
Source-grouped OOF results are primary; subject-grouped results remain separate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import rel_entr

from behavioral.pilot.common import read, sha, write
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_observation import endpoint_valid, make_target, normalized_rows
from behavioral.research.pooled_protocol import read_rows, training_signature

METRICS = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
ARMS = ("histogram", "parametric")
GROUPINGS = ("source", "subject")


def weighted_summary(records, key, weight="validation_rows"):
    """Preserve failed rows but never turn them into reported model accuracy."""
    valid = [r for r in records if r.get("status") == "converged" and key in r]
    if not valid:
        return None
    names = tuple(valid[0][key])
    if any(tuple(r[key]) != names for r in valid):
        raise ValueError("Metric schemas differ")
    weights = np.asarray([r[weight] for r in valid], float)
    return dict(weighted={n:float(np.average([r[key][n] for r in valid], weights=weights)) for n in names},
                macro_fold={n:float(np.mean([r[key][n] for r in valid])) for n in names},
                folds=len(valid), validation_rows=int(weights.sum()))


def learn_noimage(rows, k):
    """Estimate one class-balanced distribution/mean per TRAIN noise level."""
    rows = normalized_rows(rows, k)
    noises = sorted({r["noise_level"] for r in rows})
    result = {n:dict(choice=np.zeros(k+2), DT=0., RT=0., C=0.) for n in noises}
    fields = dict(DT="decision_time_s", RT="reaction_time_s", C="confidence_0_100")
    for name in ("choice", "DT", "RT", "C"):
        valid = [r for r in rows if endpoint_valid(r, name)]
        weights = balanced_weights(valid, True)
        for noise in noises:
            pairs = [(r,w) for r,w in zip(valid,weights) if r["noise_level"] == noise]
            total = sum(w for _,w in pairs)
            if total <= 0:
                raise ValueError("No TRAIN observations for a no-image endpoint/noise")
            if name == "choice":
                for row, weight in pairs:
                    result[noise][name][row["choice_vision"]] += weight / total
            else:
                result[noise][name] = float(sum(w*r[fields[name]] for r,w in pairs) / total)
    return {str(n):{key:value.tolist() if isinstance(value,np.ndarray) else value
                    for key,value in entry.items()} for n,entry in result.items()}


def predict_noimage(mapping, noises):
    """No labels, source identities, subject identities or outcomes accepted."""
    entries = [mapping[str(float(noise))] for noise in noises]
    return dict(matrix=np.asarray([e["choice"] for e in entries]),
                means={name:np.asarray([e[name] for e in entries]) for name in ("DT","RT","C")})


def metrics_for_prediction(target, prediction):
    human, model = target.matrix, prediction["matrix"]
    valid = np.isfinite(human).all(axis=1)
    midpoint = .5*(human[valid]+model[valid])
    jsd = float(np.mean(np.sum(.5*rel_entr(human[valid],midpoint)+
                               .5*rel_entr(model[valid],midpoint),axis=1))/np.log(2))
    labels = np.asarray([g[1] for g in target.groups])[valid]
    accuracy = float(np.mean(np.abs(human[valid][np.arange(valid.sum()),labels]-
                                     model[valid][np.arange(valid.sum()),labels])))
    result = dict(choice_jsd=jsd, accuracy_mae=accuracy)
    for name, metric in (("DT","DT_mean_mae_s"),("RT","RT_mean_mae_s"),("C","C_mean_mae")):
        observed = np.isfinite(target.means[name])
        if not observed.any() or not np.isfinite(prediction["means"][name][observed]).all():
            raise ValueError("No-image prediction has a missing observed condition")
        result[metric] = float(np.mean(np.abs(target.means[name][observed]-
                                               prediction["means"][name][observed])))
    return result


def ratios(metrics, fold):
    norms=fold["norms"]
    return dict(choice_jsd=metrics["choice_jsd"]/norms["choice_jsd"],
                accuracy_mae=metrics["accuracy_mae"]/fold["accuracy_margin"],
                DT_mean_mae_s=metrics["DT_mean_mae_s"]/norms["DT"],
                RT_mean_mae_s=metrics["RT_mean_mae_s"]/norms["RT"],
                C_mean_mae=metrics["C_mean_mae"]/norms["C"])


def score_curves(target, prediction):
    curves=[]
    for i,(noise,label) in enumerate(target.groups):
        curves.append(dict(noise_level=noise,label=label,
            human={name:float(target.means[name][i]) for name in ("DT","RT","C")},
            model={name:float(prediction["means"][name][i]) for name in ("DT","RT","C")},
            human_accuracy=float(target.matrix[i,label]), model_accuracy=float(prediction["matrix"][i,label]),
            unique_fraction=1.))
    return curves


def pooled_curves(records, k):
    """OOF condition summaries use endpoint-specific validation human counts."""
    valid=[r for r in records if r.get("status")=="converged"]
    if not valid:
        return None
    groups=valid[0]["condition_groups"]
    if any(r["condition_groups"]!=groups for r in valid):
        raise ValueError("OOF condition ordering differs")
    curves=[]; human_matrix=[]; model_matrix=[]
    for i,(noise,label) in enumerate(groups):
        def mean(where,name,endpoint):
            values=[r["curves"][i][where][name] for r in valid]
            weights=[r["human_valid_counts"][endpoint][i] for r in valid]
            pairs=[(v,w) for v,w in zip(values,weights) if v is not None and w>0]
            return float(np.average([v for v,w in pairs],weights=[w for v,w in pairs])) if pairs else None
        curve=dict(noise_level=noise,label=label)
        curve["human"]={n:mean("human",n,n) for n in ("DT","RT","C")}
        curve["model"]={n:mean("model",n,n) for n in ("DT","RT","C")}
        w=np.asarray([r["human_valid_counts"]["choice"][i] for r in valid],float)
        hm=np.average([r["human_response_matrix"][i] for r in valid],weights=w,axis=0)
        mm=np.average([r["native_response_matrix"][i] for r in valid],weights=w,axis=0)
        human_matrix.append(hm.tolist());model_matrix.append(mm.tolist())
        curve.update(human_accuracy=float(hm[label]),model_accuracy=float(mm[label]),
                     validation_rows=int(w.sum()),
                     unique_fraction=float(mm[:k].sum()),
                     model_mean_coverage={n:sum(r["human_valid_counts"][n][i] for r in valid
                                               if r["curves"][i]["model"][n] is not None)
                                          for n in ("DT","RT","C")})
        curves.append(curve)
    def confusion(matrix):
        output=[]
        for label in range(k):
            ids=[i for i,g in enumerate(groups) if g[1]==label]
            weights=[curves[i]["validation_rows"] for i in ids]
            output.append(np.average([matrix[i] for i in ids],weights=weights,axis=0).tolist())
        return output
    return dict(curves=curves, condition_groups=groups,
                human_response_matrix=human_matrix,native_response_matrix=model_matrix,
                human_confusion=confusion(human_matrix),model_confusion=confusion(model_matrix),
                weighting="Endpoint-specific validation human counts within condition; validation rows across folds",
                continuous_estimand="Weighted OOF fold means conditional on unique neural choices; no missing responses fabricated")


def summarize_records(records, k, expected_folds=5):
    metrics=weighted_summary(records,"metrics"); normalized=weighted_summary(records,"ratios")
    complete=len(records)==expected_folds and all(r["status"]=="converged" for r in records)
    no_missing=all(not r.get("missing_model_groups",0) for r in records if r["status"]=="converged")
    acceptance={m:bool(complete and no_missing and normalized and normalized["weighted"][m]<=1.) for m in METRICS}
    return dict(expected_folds=expected_folds,attempts_present=len(records),
                valid_folds=sum(r["status"]=="converged" for r in records),
                all_required_folds_valid=complete,all_observed_groups_predicted=no_missing,
                metrics=metrics,ratios_to_train_bootstrap=normalized,
                separate_acceptance=acceptance,
                acceptance_rule="Every required fold valid, no missing predicted endpoint condition, validation-row-weighted metric/TRAIN95percentile margin <=1",
                folds=records,oof=pooled_curves(records,k),goal_complete=False)


def render_task(task, data, output, *, model_caption="historical frozen Vision–Wang baseline"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors=dict(histogram="#2679b5",parametric="#df782d",noimage="#777777")
    source=data["source"]
    available=[(arm,source["arms"][arm]["oof"]) for arm in ARMS if source["arms"][arm]["oof"]]
    control=source["noimage"]["oof"]
    # Human OOF curves always cover all registered folds, even when one model
    # calibration failed. The confusion panel uses the most complete arm by
    # coverage alone, never by held-out score.
    base=control if control is not None else available[0][1] if available else None
    if base is None:
        raise ValueError("No OOF curves available")
    fig,axes=plt.subplots(2,3,figsize=(14,8.7),constrained_layout=True)
    names=("accuracy","DT","RT","C")
    labels=("Correct choice probability","Mean decisionTimes (s)","Mean reactionTimes (s)","Mean confidence (0–100)")
    for axis,name,label in zip(axes.flat[:4],names,labels):
        noises=sorted({c["noise_level"] for c in base["curves"]})
        def collapsed(oof,side):
            result=[]
            for noise in noises:
                selected=[c for c in oof["curves"] if c["noise_level"]==noise]
                values=[c[side+"_accuracy"] if name=="accuracy" else c[side][name] for c in selected]
                pairs=[(v,c["validation_rows"]) for v,c in zip(values,selected) if v is not None]
                result.append(float(np.average([v for v,w in pairs],weights=[w for v,w in pairs])) if pairs else np.nan)
            return result
        axis.plot(noises,collapsed(base,"human"),"o-",color="#171717",label="Human")
        for arm,oof in available:
            axis.plot(noises,collapsed(oof,"model"),"s-" if arm=="histogram" else "^--",
                      color=colors[arm],label="Wang + "+arm+f" ({source['arms'][arm]['valid_folds']}/5)",alpha=.9)
        if control:
            axis.plot(noises,collapsed(control,"model"),":",color=colors["noimage"],linewidth=2,label="No-image TRAIN control")
        axis.set(xlabel="Gray-pixel noise fraction",ylabel=label,xticks=noises)
        axis.grid(alpha=.2)
        if name=="accuracy":axis.set_ylim(0,1)
        elif name=="C":axis.set_ylim(0,100)
        else:
            top=max([v for line in axis.lines for v in line.get_ydata() if np.isfinite(v)]+[.01])
            axis.set_ylim(0,top*1.12)
        if name=="accuracy":axis.legend(fontsize=8)
    classes=data["classes"];columns=classes+["tie","no decision"]
    most_complete = max(available,key=lambda a:source["arms"][a[0]]["valid_folds"]) if available else None
    for axis,matrix,title in ((axes.flat[4],base["human_confusion"],"Human pooled responses"),
                              (axes.flat[5],most_complete[1]["model_confusion"] if most_complete else None,
                               "Frozen Wang pooled responses")):
        if matrix is None:
            axis.text(.5,.5,"No valid model fit",ha="center",va="center");axis.axis("off");continue
        array=np.asarray(matrix)
        handle=axis.imshow(array,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        axis.set(xticks=range(len(columns)),xticklabels=columns,yticks=range(len(classes)),
                 yticklabels=classes,xlabel="Response",ylabel="True class",title=title)
        axis.tick_params(axis="x",rotation=25)
        for row in range(len(classes)):
            for col in range(len(columns)):
                axis.text(col,row,f"{array[row,col]:.2f}",ha="center",va="center",
                          color="white" if array[row,col]>.55 else "black",fontsize=9)
        fig.colorbar(handle,ax=axis,fraction=.035)
    complete=all(source["arms"][arm]["all_required_folds_valid"] for arm in ARMS)
    fig.suptitle(f"{task}: {model_caption} | source-grouped OOF"+
                 ("" if complete else " | PARTIAL / INVALID FOLDS")+"\nSame20subjects; descriptive internal validation; no model-family winner selected",fontsize=12)
    target=(output/f"{task}_pooled_oof.png").resolve()
    fig.savefig(target,dpi=180);plt.close(fig)
    return target


def run(protocol_path, fits_root, output, *, allow_partial=False):
    protocol_path,fits_root,output=map(lambda p:Path(p).resolve(),(protocol_path,fits_root,output))
    if output.exists():raise FileExistsError("Choose a fresh summary directory")
    protocol=read(protocol_path)
    if protocol.get("schema")!="pooled_human_fit_protocol_v1":raise ValueError("Registered protocol required")
    digest=sha(protocol_path);checked={}
    def check(path,expected):
        path=str(Path(path).resolve())
        if path not in checked:checked[path]=sha(path)
        if checked[path]!=expected:raise ValueError("Changed bound input: "+path)
    for name in ("trials","cohort","preprocessing_manifest"):
        check(protocol["dataset"][name+"_path"],protocol["dataset"][name+"_sha256"])
    human=read_rows(protocol["dataset"]["trials_path"])
    records={};sources=[];native_schemas=set()
    for path in sorted(fits_root.glob("*/result.json")):
        fit=read(path)
        if fit.get("schema")!="pooled_mean_observation_fold_v1":continue
        binding=fit["binding"]
        if binding["protocol_sha256"]!=digest or binding["dataset"]!=protocol["dataset"]:
            raise ValueError("A fit belongs to another protocol/dataset")
        for prefix in ("native","native_proof","allowance"):
            check(binding[prefix+"_path"],binding[prefix+"_sha256"])
        native_schemas.add(read(binding['native_proof_path'])['schema'])
        key=(binding["task"],binding["grouping"],int(binding["fold"]),binding["confidence"])
        if key in records:raise ValueError("Duplicate fit attempt; never choose a result by validation score")
        records[key]=(fit,path);sources.append(dict(path=str(path),sha256=sha(path)))
    expected={(task,group,fold,arm) for task in protocol["tasks"] for group in GROUPINGS
              for fold in range(5) for arm in ARMS}
    if set(records)-expected:raise ValueError("Unregistered task/arm/fold")
    missing=sorted(expected-set(records))
    if missing and not allow_partial:raise ValueError(f"Missing{len(missing)} registered attempts; use --allow-partial explicitly")
    current_pilot=native_schemas=={'locked_trained_full_noisy_pilot_bank_v1'}
    if current_pilot:
        caption="current locked trained Vision–Wang | full-stimulus R1 pilot"
        scope="Current locked trained full-presented-noisy-stimulus R1 pilot; not final R10 confirmation"
    else:
        if native_schemas!={'robust_wang_full_repeated_bank_v1'}:
            raise ValueError('Unrecognized/mixed native model scopes; do not relabel them as historical')
        caption="historical frozen Vision–Wang baseline"
        scope="Historical frozen activation/linear-temporal Vision–Wang control; not the newer trained/kernel model"
    ledgers=[];outer_charges={task:0. for task in protocol["tasks"]};ledger_results=set();budget_before={}
    for name in ("outer_ledger.json","remaining_folds_outer_ledger.json"):
        path=fits_root/name
        if not path.exists():continue
        ledger=read(path)
        if ledger["status"]!="complete" or ledger["protocol_sha256"]!=digest:
            raise ValueError("Execution ledger is incomplete or belongs to another protocol")
        check(ledger["plan_path"],ledger["plan_sha256"])
        if ledger.get("prior_ledger_sha256"):
            check(fits_root/"outer_ledger.json",ledger["prior_ledger_sha256"])
        if ledger.get('budget_source_path'):
            check(ledger['budget_source_path'],ledger['budget_source_sha256'])
            prior=read(ledger['budget_source_path'])
            for task,value in ledger['retained_before_run'].items():
                prior_remaining=prior['observed_fit_costs'][task]['retained_after_outer_process_charges']
                if value!=prior_remaining or task in budget_before:
                    raise ValueError('Prior local fitting charges were reset or duplicated')
                budget_before[task]=float(value)
        for relative,expected_sha in ledger["code_sha256"].items():check(ROOT/relative,expected_sha)
        for attempt in ledger["attempts"]:
            check(attempt["log_path"],attempt["log_sha256"])
            check(attempt["result_path"],attempt["result_sha256"])
            identity=str(Path(attempt["result_path"]).resolve())
            if identity in ledger_results:raise ValueError("A fit was charged twice across ledgers")
            ledger_results.add(identity)
            outer_charges[attempt["task"]]+=float(attempt["process_wall_seconds"])
        ledgers.append(dict(path=str(path),sha256=sha(path),code_hashes_verified=True,
                            total_process_wall_seconds=ledger["total_process_wall_seconds"]))
    if ledgers and ledger_results!={str(path.resolve()) for fit,path in records.values()}:
        raise ValueError("Execution ledgers and result set differ")
    result=dict(schema="pooled_human_fit_comparison_v1",status="complete" if not missing else "partial",
        binding=dict(protocol_path=str(protocol_path),protocol_sha256=digest,dataset=protocol["dataset"],
                     fit_results=sources,summary_code_sha256=sha(__file__),
                     execution_ledgers=ledgers,
                     pooled_observation_code_sha256=sha(ROOT/"behavioral/research/pooled_observation.py"),
                     pooled_protocol_code_sha256=sha(ROOT/"behavioral/research/pooled_protocol.py")),
        expected_attempts=len(expected),attempts_present=len(records),missing_attempts=[list(k) for k in missing],
        primary_grouping="source",subject_grouping_reported_separately=True,
        arms_predeclared=list(ARMS),winner_selected=False,
        scientific_scope="Pooled reproduction of the same20participants/task with adaptively inspected historical stimuli; not a fresh independent final test",
        model_scope=scope, native_scope_schemas=sorted(native_schemas),
        normalized_score_rule="Per-fold raw metric/TRAIN-only200-bootstrap95percentile margin (registered numerical floors retained), then validation-row-weighted mean",
        noimage_scope="TRAIN-only class-balanced response frequencies and arithmetic means by noise; no true label, source or human outcome is passed at prediction",
        tasks={},goal_complete=False,independent_final_test=False)
    result["observed_fit_costs"]={task:dict(
        charged_wall_seconds=sum(float(f.get("charged_wall_seconds",0.)) for (t,g,i,a),(f,p) in records.items() if t==task),
        missing_cost_records=sum("charged_wall_seconds" not in f for (t,g,i,a),(f,p) in records.items() if t==task),
        retained_seconds_before_run=budget_before.get(task,protocol.get("execution_budget",{}).get("tasks",{}).get(task,{}).get("remaining_seconds_before_run")),
        note="Includes successful and failed result records; launcher/import buffers are charged separately by the root execution ledger. No allowance is reset here.")
        for task in protocol["tasks"]}
    for task,entry in result["observed_fit_costs"].items():
        entry["outer_process_charged_seconds"]=outer_charges[task] if ledgers else None
        before=entry["retained_seconds_before_run"]
        entry["retained_after_outer_process_charges"]=(before-outer_charges[task] if ledgers and before is not None else None)
    for task,spec in protocol["tasks"].items():
        k=len(spec["classes"]);rows=[r for r in human if r["task"]==task]
        task_result=dict(classes=spec["classes"],human_rows=len(rows))
        for grouping in GROUPINGS:
            arm_records={a:[] for a in ARMS};control_records=[]
            field="source_id" if grouping=="source" else "subject_id"
            for fold in spec["folds"][grouping]:
                index=int(fold["fold"]);train=[r for r in rows if r[field] in set(fold["train_ids"])]
                validation=[r for r in rows if r[field] in set(fold["validation_ids"])]
                if training_signature(train)!=fold["train_signature"]:raise ValueError("Actual TRAIN signature changed")
                target=make_target(validation,k,norms=fold["norms"])
                mapping=learn_noimage(train,k);prediction=predict_noimage(mapping,[g[0] for g in target.groups])
                control=dict(status="converged",fold=index,validation_rows=len(validation),
                    train_signature=fold["train_signature"],mapping=mapping,
                    train_bootstrap=dict(norms=fold["norms"],accuracy_margin=fold["accuracy_margin"],
                                         human_human_margins=fold["human_human_margins"],bootstrap=fold["bootstrap"]),
                    metrics=metrics_for_prediction(target,prediction),human_valid_counts=target.counts,
                    condition_groups=[list(g) for g in target.groups],curves=score_curves(target,prediction),
                    human_response_matrix=target.matrix.tolist(),native_response_matrix=prediction["matrix"].tolist())
                control["ratios"]=ratios(control["metrics"],fold);control_records.append(control)
                for arm in ARMS:
                    key=(task,grouping,index,arm)
                    if key not in records:continue
                    fit,path=records[key]
                    record=dict(status=fit["status"],fold=index,result_path=str(path),result_sha256=sha(path),
                                validation_rows=len(validation),charged_wall_seconds=fit.get("charged_wall_seconds"),
                                error=fit.get("error"),
                                train_bootstrap=control["train_bootstrap"])
                    if fit["status"]=="converged":
                        if fit["validation_rows"]!=len(validation) or fit["binding"]["train_signature"]!=fold["train_signature"]:
                            raise ValueError("Fit fold row coverage/signature changed")
                        saved=fit["validation"]
                        if saved["condition_groups"]!=[list(g) for g in target.groups]:raise ValueError("Condition order changed")
                        record.update(metrics={m:float(saved[m]) for m in METRICS},
                            missing_model_groups=sum(e["missing_model_groups"] for e in saved["endpoint_errors"].values()),
                            curves=saved["curves"],human_valid_counts=saved["human_valid_counts"],
                            condition_groups=saved["condition_groups"],human_response_matrix=saved["human_response_matrix"],
                            native_response_matrix=saved["native_response_matrix"])
                        record["ratios"]=ratios(record["metrics"],fold)
                        record["noimage_on_same_validation"]={"metrics":control["metrics"],"ratios":control["ratios"]}
                    arm_records[arm].append(record)
            summary=dict(arms={a:summarize_records(rs,k) for a,rs in arm_records.items()},
                         noimage=summarize_records(control_records,k))
            for arm,arm_summary in summary["arms"].items():
                matched=[c for c in control_records if any(r["fold"]==c["fold"] and r["status"]=="converged" for r in arm_records[arm])]
                arm_summary["matched_noimage_metrics"]=weighted_summary(matched,"metrics")
                if arm_summary["metrics"]:
                    arm_summary["model_minus_noimage"]=dict(
                        weighted={m:arm_summary["metrics"]["weighted"][m]-arm_summary["matched_noimage_metrics"]["weighted"][m] for m in METRICS},
                        interpretation="Negative favors Wang; same validation folds/rows; no significance or winner claim")
            task_result[grouping]=summary
        result["tasks"][task]=task_result
    output.mkdir(parents=True)
    figures={task:render_task(task,data,output,model_caption=caption) for task,data in result["tasks"].items()}
    report=["گزارش کوتاهٔ برازش تجمیعی انسان–مدل","",
        ("این مقایسه مربوط به نسخهٔ trained قفل‌شده روی تمام محرک‌های نویزی با R1 است؛ تأیید نهایی R10 نیست. ارزیابی تصویر و فرد جدا هستند." if current_pilot else "این مقایسه مربوط به خط پایهٔ تاریخی ثابت است؛ مدل جدیدتر آموزش‌دیده نیست. ارزیابی برون‌بخشی تصویر مبنای اصلی و ارزیابی فرد جداگانه است."),
        "همان۲۰فرد هر مسئله استفاده شده‌اند؛ نتیجه آزمون مستقل روی جمعیت تازه نیست. هیچ برنده‌ای با نتایج کنارگذاشته‌شده انتخاب نشده و هدف کامل اعلام نمی‌شود.",
        "کنترل بدون اطلاعات تصویر فقط از دادهٔ TRAIN، فراوانی پاسخ و میانگین زمان/اطمینان هر نویز را یاد می‌گیرد. پیش‌بینی آن برای همهٔ کلاس‌ها یکسان است.",""]
    for task,data in result["tasks"].items():
        report.append(task+" — دادهٔ انسانی: "+str(data["human_rows"]))
        for grouping in GROUPINGS:
            for arm in (*ARMS,"noimage"):
                entry=data[grouping]["noimage"] if arm=="noimage" else data[grouping]["arms"][arm]
                if not entry["metrics"]:
                    report.append(f"{grouping}/{arm}: برازش معتبر موجود نیست.");continue
                raw=entry["metrics"]["weighted"];rat=entry["ratios_to_train_bootstrap"]["weighted"]
                report.append(f"{grouping}/{arm}: {entry['valid_folds']}/5 بخش معتبر؛ JSD={raw['choice_jsd']:.4f}؛ خطای دقت={100*raw['accuracy_mae']:.2f} واحد درصد؛ DT={raw['DT_mean_mae_s']:.3f}s؛ RT={raw['RT_mean_mae_s']:.3f}s؛ اطمینان={raw['C_mean_mae']:.2f} امتیاز.")
                report.append("نسبت خطا به تغییرپذیری TRAIN (≤۱ مطلوب): "+", ".join(f"{m}={rat[m]:.2f}" for m in METRICS))
                report.append("پذیرش جداگانه: "+json.dumps(entry["separate_acceptance"],ensure_ascii=False))
        report.append("")
    report_path=output/"report_fa.txt";report_path.write_text("\n".join(report),encoding="utf-8")
    result["artifacts"]=dict(figures={t:dict(path=str(p),sha256=sha(p)) for t,p in figures.items()},
                             report=dict(path=str(report_path),sha256=sha(report_path)))
    result["all_40_attempts_present"]=len(records)==len(expected)
    result["all_40_fits_converged"]=len(records)==len(expected) and all(v[0]["status"]=="converged" for v in records.values())
    write(output/"comparison.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","fits-root","output"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args();result=run(args.protocol,args.fits_root,args.output,allow_partial=args.allow_partial)
    print(json.dumps(dict(output=str((args.output/'comparison.json').resolve()),status=result["status"],
                          attempts=result["attempts_present"],all_fits_converged=result["all_40_fits_converged"])))
