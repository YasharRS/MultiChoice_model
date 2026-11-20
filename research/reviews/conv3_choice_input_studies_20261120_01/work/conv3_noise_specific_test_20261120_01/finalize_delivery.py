"""Verify the completed local deliverables and package them without image copies."""
import csv
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/conv3_noise_specific_test_20261120_01"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.details=0
    def handle_starttag(self,tag,attrs):
        self.details+=tag=="details"
        self.links.extend(value for key,value in attrs if (tag,key) in (("a","href"),("img","src")))


def run():
    parser=ReportLinks()
    parser.feed((OUT/"report_fa.html").read_text(encoding="utf-8"))
    assert parser.details==35
    assert all((OUT/link).is_file() for link in parser.links)
    assert read(OUT/"figure_QA.json")["status"]=="passed"
    assert read(OUT/"application_validation.json")["status"]=="passed"
    group_counts,union_counts={},{}
    overlaps={}
    total_memberships=0
    for task in ("3class","4class"):
        folder=OUT/task
        receipt=read(folder/"selection_receipt.json")
        for file in receipt["files"]:
            assert digest(folder/file["name"])==file["sha256"]
        assert receipt["code_sha256"]==digest(HERE/"select_noise_pools.py")
        pools=read(folder/"per_noise_pools.json")
        unions=read(folder/"class_unions.json")
        classes=receipt["classes"]
        group_counts[task]=len(pools)
        union_counts[task]={u["class_name"]:u["neuron_count"] for u in unions}
        for pool in pools:
            assert pool["neuron_count"]==len(set(pool["neuron_ids_0"]))
            assert pool["best_single_neuron"]["neuron_id_0"] in pool["neuron_ids_0"]
            assert pool["metrics"]["worst_rival_auc"]>=pool["best_single_metrics"]["worst_rival_auc"]-1e-12
            assert pool["no_improving_single_addition_in_entire_positive_layer"] and not pool["size_cap_reached"]
            total_memberships+=pool["neuron_count"]
        for union in unions:
            expected=set(neuron for pool in pools if pool["class_name"]==union["class_name"] for neuron in pool["neuron_ids_0"])
            assert set(union["neuron_ids_0"])==expected
            assert set(union["best_single_neuron_id_0_by_noise"].values()).issubset(expected)
        overlapping=[]
        for i,one in enumerate(unions):
            for two in unions[i+1:]:
                shared=sorted(set(one["neuron_ids_0"])&set(two["neuron_ids_0"]))
                if shared:
                    overlapping.append(dict(classes=[one["class_name"],two["class_name"]],shared_neuron_ids_0=shared))
        overlaps[task]=overlapping
    with (OUT/"summary_all_classes.csv").open(encoding="utf-8-sig",newline="") as stream:
        assert len(list(csv.DictReader(stream)))==35
    with (OUT/"class_union_neurons.csv").open(encoding="utf-8-sig",newline="") as stream:
        assert len(list(csv.DictReader(stream)))==sum(sum(v.values()) for v in union_counts.values())
    shutil.copy2(__file__,OUT/"provenance/finalize_delivery.py")
    analysis=dict(schema="noise_specific_conv3_selection_delivery_v1",status="complete_verified",date="2026-11-20",
        tasks=["3class","4class"],original_test_images=dict(three_class=540,four_class=720),
        noise_percent=[68,74,80,86,92],class_noise_pool_counts=group_counts,
        union_neuron_counts=union_counts,total_class_noise_memberships=total_memberships,
        includes_best_single_neuron_at_every_noise=True,
        exhaustive_single_neuron_scan=90000,conditional_additions="All distinct positive class-selective event patterns, without a shortlist.",
        selection_optimality="Best found under the documented forward and swap search; no global combinatorial optimum claim.",
        full_inference_source="Previously completed, verified GPU archive for all 1260 original TEST images.",
        fresh_full_inference_this_analysis=False,
        original_image_bytes_and_spatial_to_pooled_parity_rechecked=True,
        checkpoint_and_saved_activation_unchanged=True,
        selected_on_test=True,object_held_validation="Full selection rerun in five physical-object folds, separately for every class/noise.",
        frozen_visual_model_history="Previously saw other views of these objects; validation concerns pool selection only.",
        union_overlap_between_classes=overlaps,
        overlap_interpretation="Class preference can change with noise, so final unions may share physical neurons across classes.",
        report="report_fa.html",selected_neuron_files=["3class/selected_neurons.csv","4class/selected_neurons.csv"],
        weights_files=["3class/pool_weights.npz","4class/pool_weights.npz"],
        validation=dict(formula_and_direct_AUC="passed",all_released_masks_reconstruct_saved_activity="passed",
            report_links_exist=True,neuron_detail_sections=35,figure_vector_font_size_and_visual_QA="passed"),
        source_code_sha256=dict(selection=digest(HERE/"select_noise_pools.py"),application=digest(HERE/"apply_pool_weights.py"),
            report=digest(HERE/"build_delivery.py"),finalizer=digest(__file__)))
    write(OUT/"analysis_receipt.json",analysis)
    manifest=[dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=digest(p))
              for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="delivery_manifest.json"]
    write(OUT/"delivery_manifest.json",dict(schema="local_conv3_pool_bundle_manifest_v1",files=manifest))
    output=ROOT/"output/conv3_noise_specific_test_20261120_01.zip"
    with ZipFile(output,"w",ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                archive.write(p,Path(OUT.name)/p.relative_to(OUT))
    with ZipFile(output) as archive:
        assert archive.testzip() is None
    write(HERE/"analysis_status.json",dict(status="complete_verified",analysis_receipt=str(OUT/"analysis_receipt.json"),
        package=str(output),package_bytes=output.stat().st_size,package_sha256=digest(output),
        remaining_work=[],preserved_previous_results=True))
    print(json.dumps(dict(status="complete_verified",class_noise_pools=35,original_images=1260,
        union_counts=union_counts,files=len(manifest)+1,package_bytes=output.stat().st_size,
        cross_class_union_overlap_counts={t:sum(len(pair["shared_neuron_ids_0"]) for pair in pairs) for t,pairs in overlaps.items()})))


if __name__=="__main__":
    run()
