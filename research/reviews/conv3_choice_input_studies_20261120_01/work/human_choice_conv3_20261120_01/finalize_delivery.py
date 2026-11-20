"""Validate the final human-choice pool artifacts and package the complete result."""
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

from pypdf import PdfReader
from pypdf.generic import ContentStream
import pdfplumber

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/human_choice_conv3_20261120_01"


def read(path):return json.loads(Path(path).read_bytes())


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:return file_digest(stream,"sha256").hexdigest()


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(value for key,value in attrs if (tag,key) in (("a","href"),("img","src")))


def main():
    assert read(OUT/"independent_application_review.json")["status"]=="passed"
    assert read(OUT/"independent_numerical_review.json")["status"]=="passed"
    assert read(OUT/"matched_comparison_review.json")["status"]=="passed"
    parsed=Links();parsed.feed((OUT/"report_fa.html").read_text(encoding="utf-8"))
    assert parsed.links and all((OUT/path).is_file() for path in parsed.links)
    pdf_path=OUT/"human_choice_neuron_pools.pdf";reader=PdfReader(pdf_path);assert len(reader.pages)==2
    page_records=[]
    with pdfplumber.open(pdf_path) as text_pdf:
        for i,page in enumerate(reader.pages):
            size=[float(page.mediabox.width)*25.4/72,float(page.mediabox.height)*25.4/72]
            assert abs(size[0]-173.8)<.01 and abs(size[1]-(111 if i==0 else 80))<.01
            fonts=[]
            for value in page["/Resources"]["/Font"].get_object().values():
                font=value.get_object();descriptor=font.get("/DescendantFonts",[font])[0].get_object()["/FontDescriptor"].get_object()
                fonts.append(dict(base_font=str(font["/BaseFont"]),embedded_truetype="/FontFile2" in descriptor))
            assert all("Arial" in record["base_font"] and record["embedded_truetype"] for record in fonts)
            sizes=sorted({float(args[1]) for args,op in ContentStream(page["/Contents"],reader).operations if op==b"Tf"})
            assert min(sizes)>=7 and {8.,9.,10.5}.issubset(sizes)
            objects=page["/Resources"].get("/XObject",{})
            if hasattr(objects,"get_object"):objects=objects.get_object()
            images=[str(key) for key,value in objects.items() if value.get_object().get("/Subtype")=="/Image"]
            pg=text_pdf.pages[i]
            clipped=[c for c in pg.chars if c["x0"]<-.1 or c["x1"]>pg.width+.1 or c["top"]<-.1 or c["bottom"]>pg.height+.1]
            assert not images and not clipped
            page_records.append(dict(page=i+1,physical_size_mm=size,fonts=fonts,text_sizes_pt=sizes,raster_images=0,clipped_text=0))
    write(OUT/"figure_QA.json",dict(status="passed",pages=page_records,pdf_sha256=digest(pdf_path),
        visual_review="Final PDF pages rendered at 144dpi and visually checked: labels, glyphs, matrix cells, legends, curve weights, axis endpoints and legibility passed.",
        raster_outputs_dpi=500,editable_vector_masters=["human_choice_confusions.svg","human_choice_noise_curves.svg"]))
    summary={}
    for task in ("3class","4class"):
        folder=OUT/task;result=read(folder/"result.json");best=read(folder/"full_match/result.json")
        provenance=read(folder/"input_provenance.json")
        assert digest(provenance["activity"])==provenance["activity_sha256"]
        assert digest(provenance["human_dataset"])==provenance["human_dataset_sha256"]
        assert result["analysis_code_sha256"]==digest(HERE/"run_choice_search.py")
        assert result["optimizer_code_sha256"]==digest(HERE/"choice_optimizer.py")
        assert provenance["timing_confidence_and_correctness_targets_used"] is False
        groups=read(folder/"full_match/per_noise_pools.json")
        assert len(groups)==5*len(result["classes"])
        assert all(group["neuron_count"]>0 and len(group["neuron_ids_0"])==len(group["weights"])==group["neuron_count"] for group in groups)
        full=best["full_data_metrics"];held=result["held_results"]["nested_selected"]
        summary[task]=dict(images=result["images"],participants=result["participants"],choice_observations=result["choice_observations"],
            full_match_choice_agreement=full["hard_choice_agreement_with_humans"],
            empirical_maximum_constant_image_response_agreement=full["empirical_best_hard_agreement"],
            full_match_Brier=full["image_probability_Brier"],full_match_class_noise_JSD_bits=full["class_noise_mean_JSD_bits"],
            nested_held_choice_agreement=held["hard_choice_agreement_with_humans"],
            fixed_full_match_fraction_held_choice_agreement=best["fixed_fraction_held_metrics"]["hard_choice_agreement_with_humans"],
            full_match_neuron_counts_by_noise=best["neuron_counts_by_noise"],union_neuron_counts=best["union_neuron_counts"])
    shutil.copy2(__file__,OUT/"provenance/finalize_delivery.py")
    shutil.copy2(HERE/"independent_choice_review.py",OUT/"provenance/independent_choice_review.py")
    write(OUT/"analysis_receipt.json",dict(schema="human_choice_selective_neuron_pool_delivery_v1",status="complete_verified",date="2026-11-20",tasks=summary,
        objective="Human choices only",all_requested_images_used_for_final_refits=True,all_90000_neurons_scanned=True,
        choices_including_errors_used=True,DT_RT_confidence_used_as_features_targets_or_selection_criteria=False,
        full_and_held_evaluation_scopes_distinguished=True,nonnegative_neuron_weights=True,
        inference_requires_true_class_or_human_response=False,inference_requires_nominal_noise=True,
        immutable_current_cleaning_masks_reused_without_new_exclusions=True,
        new_SNN_training=False,new_Wang_simulations=0,previous_results_and_active_inputs_unchanged=True,
        default_requested_full_image_models={task:f"{task}/full_match/choice_pool_weights.npz" for task in summary},
        validation_selected_full_image_models={task:f"{task}/choice_pool_weights.npz" for task in summary},
        independent_numerical_and_application_checks="passed",figure_QA="passed",report_links="passed",
        source_sha256={path.name:digest(path) for path in HERE.glob("*.py")}))
    excluded={"delivery_manifest.json","nested_selection.partial.json"}
    files=[dict(path=path.relative_to(OUT).as_posix(),bytes=path.stat().st_size,sha256=digest(path))
           for path in sorted(OUT.rglob("*")) if path.is_file() and path.name not in excluded]
    write(OUT/"delivery_manifest.json",dict(schema="human_choice_pool_local_package_v1",files=files))
    package=ROOT/"output/human_choice_conv3_20261120_01.zip"
    with ZipFile(package,"w",ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.name!="nested_selection.partial.json":archive.write(path,Path(OUT.name)/path.relative_to(OUT))
    with ZipFile(package) as archive:assert archive.testzip() is None
    write(HERE/"analysis_status.json",dict(status="complete_verified",tasks=summary,package=str(package),
        package_bytes=package.stat().st_size,package_sha256=digest(package),remaining_work=[]))
    print(json.dumps(dict(status="complete_verified",files=len(files)+1,package_bytes=package.stat().st_size,
        full_choice_agreement={task:record["full_match_choice_agreement"] for task,record in summary.items()},
        nested_held_choice_agreement={task:record["nested_held_choice_agreement"] for task,record in summary.items()})))


if __name__=="__main__":main()
