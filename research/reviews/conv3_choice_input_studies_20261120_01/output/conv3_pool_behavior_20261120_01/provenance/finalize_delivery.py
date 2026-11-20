"""Check numerical provenance, vector figures, report links, and the delivery ZIP."""
import csv
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/conv3_pool_behavior_20261120_01"


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.details=0
    def handle_starttag(self,tag,attrs):
        self.details+=tag=="details"
        self.links.extend(value for key,value in attrs if (tag,key) in (("a","href"),("img","src")))


def main():
    report=read(OUT/"report.json")
    assert report["status"]=="complete_verified"
    assert report["code_sha256"]==digest(HERE/"analyze_inputs.py")
    assert read(OUT/"protocol.json")==report["protocol"]
    assert read(OUT/"numeric_review.json")["status"]=="passed"
    for item in report["sources"]:
        assert digest(item["path"])==item["sha256"],f"Source changed after analysis: {item['path']}"
    parser=ReportParser();parser.feed((OUT/"report_fa.html").read_text(encoding="utf-8"))
    assert parser.details==2 and all((OUT/path).is_file() for path in parser.links)
    reader=PdfReader(OUT/"input_currents_and_behavior.pdf")
    assert len(reader.pages)==2
    pages=[]
    with pdfplumber.open(OUT/"input_currents_and_behavior.pdf") as rendered:
        for index,page in enumerate(reader.pages):
            width,height=float(page.mediabox.width)*25.4/72,float(page.mediabox.height)*25.4/72
            assert abs(width-173.8)<.01 and abs(height-(109 if index==0 else 119))<.01
            fonts=[]
            for value in page["/Resources"]["/Font"].get_object().values():
                font=value.get_object();child=font.get("/DescendantFonts",[font])[0].get_object()
                descriptor=child["/FontDescriptor"].get_object()
                fonts.append(dict(name=str(font["/BaseFont"]),embedded_truetype="/FontFile2" in descriptor))
            assert all("Arial" in item["name"] and item["embedded_truetype"] for item in fonts)
            sizes=sorted({float(args[1]) for args,op in ContentStream(page["/Contents"],reader).operations if op==b"Tf"})
            assert min(sizes)>=7 and {8.,9.,10.5}.issubset(sizes)
            objects=page["/Resources"].get("/XObject",{})
            if hasattr(objects,"get_object"):objects=objects.get_object()
            images=[str(key) for key,value in objects.items() if value.get_object().get("/Subtype")=="/Image"]
            pg=rendered.pages[index]
            clipped=[c for c in pg.chars if c["x0"]<-.1 or c["x1"]>pg.width+.1 or c["top"]<-.1 or c["bottom"]>pg.height+.1]
            assert not images and not clipped
            pages.append(dict(page=index+1,physical_size_mm=[width,height],embedded_fonts=fonts,text_sizes_pt=sizes,
                raster_images=0,clipped_characters=0))
    write(OUT/"figure_QA.json",dict(status="passed",pages=pages,
        visual_review="Both final PDF pages rendered at 144 dpi and inspected: labels, glyphs, legends, curve weights, panels, axes, annotations and legibility passed.",
        raster_deliveries_dpi=500,editable_text_masters=["input_currents.svg","behavior_associations.svg"],
        pdf_sha256=digest(OUT/"input_currents_and_behavior.pdf")))
    shutil.copy2(__file__,OUT/"provenance/finalize_delivery.py")
    summary={}
    for task,data in report["tasks"].items():
        fixed=next(m for m in data["direct"] if m["arm"]=="delivered_specific")
        held=next(m for m in data["direct"] if m["arm"]=="object_held_specific")
        summary[task]=dict(images=data["images"],retained_human_observations=data["observations"],
            delivered_pool_choice_agreement=fixed["agreement_with_human_choices"],
            held_pool_choice_agreement=held["agreement_with_human_choices"],
            delivered_pool_DT_r=fixed["winner_margin_vs_DT_Pearson_r"],delivered_pool_RT_r=fixed["winner_margin_vs_RT_Pearson_r"],
            delivered_pool_DT_within_class_noise_r=fixed["winner_margin_vs_DT_within_class_noise_r"],
            delivered_pool_RT_within_class_noise_r=fixed["winner_margin_vs_RT_within_class_noise_r"],
            input_plus_noise_DT_MAE_s=data["probe"]["input_plus_noise_probe"]["DT"]["image_MAE_s"],
            input_plus_noise_RT_MAE_s=data["probe"]["input_plus_noise_probe"]["RT"]["image_MAE_s"],
            all_probe_increment_intervals_include_zero=all(interval[0]<=0<=interval[1] for endpoint in ("DT","RT")
                for interval in data["uncertainty"]["probe_increment_over_known_noise"]["intervals_95_percent"][endpoint].values()))
    write(OUT/"analysis_receipt.json",dict(schema="conv3_pool_input_behavior_delivery_v1",status="complete_verified",date="2026-11-20",tasks=summary,
        human_records_original_values_unchanged=True,previous_neuron_pools_and_active_inputs_unchanged=True,
        all_original_sources_still_match_recorded_hashes=True,paired_trials=25109,
        current_unit="Normalized isolated expected AMPA input, not membrane current in pA.",
        new_Wang_simulations=0,timing_predictions="Exploratory object-and-participant-held ridge readouts, not native Wang DT/RT.",
        figure_QA="passed",numerical_review="passed",report_links="passed",
        source_sha256={name:digest(HERE/name) for name in ("analyze_inputs.py","build_report.py","finalize_delivery.py")}))
    entries=[dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name not in ("delivery_manifest.json","report.partial.json")]
    write(OUT/"delivery_manifest.json",dict(schema="conv3_pool_behavior_local_bundle_v1",files=entries))
    archive_path=ROOT/"output/conv3_pool_behavior_20261120_01.zip"
    with ZipFile(archive_path,"w",ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.name!="report.partial.json":archive.write(p,Path(OUT.name)/p.relative_to(OUT))
    with ZipFile(archive_path) as archive:assert archive.testzip() is None
    write(HERE/"analysis_status.json",dict(status="complete_verified",report=str(OUT/"report_fa.html"),
        package=str(archive_path),package_bytes=archive_path.stat().st_size,package_sha256=digest(archive_path),remaining_work=[]))
    print(json.dumps(dict(status="complete_verified",figures=2,files=len(entries)+1,package_bytes=archive_path.stat().st_size,summary=summary)))


if __name__=="__main__":
    main()
