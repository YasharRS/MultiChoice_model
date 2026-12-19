from common import *
from pypdf import PdfReader
from PIL import Image
from html.parser import HTMLParser
import subprocess, csv, zipfile, shutil

manifest=read(OUT/'review_manifest.json')
checks=[]
def audit_pdf(path,width=None,height=None):
    r=PdfReader(path);fonts={};images=0
    for page in r.pages:
        images+=len(page.images)
        for font in page['/Resources'].get('/Font',{}).values():
            font=font.get_object();name=str(font.get('/BaseFont',''))
            f=font.get('/DescendantFonts',[font])[0].get_object()
            fd=f.get('/FontDescriptor',{});fd=fd.get_object()if hasattr(fd,'get_object')else fd
            fonts[name]=any(k in fd for k in ['/FontFile','/FontFile2','/FontFile3'])
    assert images==0,(path,images)
    assert all('Arial' in name and embedded for name,embedded in fonts.items()),fonts
    if width:
        box=r.pages[0].mediabox
        assert abs(float(box.width)*25.4/72-width)<.001
        assert abs(float(box.height)*25.4/72-height)<.001
    return dict(file=str(path.relative_to(OUT)),pages=len(r.pages),fonts=fonts,raster_images=images,sha256=sha(path))

for q in manifest['figures']:
    name=q['name'];pdf=OUT/'figures'/f'{name}.pdf'
    checks.append(audit_pdf(pdf,q['width_mm'],q['height_mm']))
    svg=(OUT/'figures'/f'{name}.svg').read_text(encoding='utf-8')
    assert '<text' in svg and '<image' not in svg,name
    png=Image.open(OUT/'figures'/f'{name}.png')
    assert all(abs(a-b/25.4*500)<=1 for a,b in zip(png.size,[q['width_mm'],q['height_mm']])),(name,png.size)
    subprocess.run(['pdftoppm','-r','96','-singlefile','-png',str(pdf),str(OUT/'figures'/f'{name}_final_size')],check=True,capture_output=True)
checks.append(audit_pdf(OUT/'ANALYSIS-REVIEW.pdf'))
assert checks[-1]['pages']==14
class Links(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ['href','src'] and value and not value.startswith(('http','#','data:')):self.paths.append(value)
parser=Links();parser.feed((OUT/'REVIEW-FA.html').read_text(encoding='utf-8'))
assert all((OUT/path).is_file()for path in parser.paths)
for file,key in [('manuscript.pdf','frozen_manuscript_sha256'),('main.tex','frozen_main_sha256'),('appendix.tex','frozen_appendix_sha256')]:
    assert sha(P/file)==manifest['manuscript_hashes'][key]
assert read(OUT/'qa/html_checks.json')['passed']
assert read(OUT/'data/behavior_agreement_check.json')
for file in ['qa_review.cjs','final_qa.py']:shutil.copy2(W/file,OUT/'scripts'/file)
record=dict(date='2026-11-27',passed=True,figures=11,pdf_pages=14,PDF_checks=checks,html_local_links_verified=len(parser.paths),html_desktop_mobile=read(OUT/'qa/html_checks.json'),manuscript_unchanged=True,editable_SVG_text=True,PNG_dpi=500,source_provenance='Each analysis authenticates its source files; per-analysis source receipts and independent numerical checks included.',visual_review='Automated PDF and desktop/mobile layout checks. Manual review is separate.',native_runs_created=0)
dump(OUT/'QUALITY-CHECKS.json',record)
archive=OUT/'manuscript_extensions_review_20261127.zip'
files=[]
for file in OUT.rglob('*'):
    if not file.is_file() or file.suffix.lower() in ('.zip','.pyc') or file==archive or file.suffix=='.npz'or 'qa'in file.relative_to(OUT).parts or file.name.endswith('_final_size.png'):continue
    files.append(file)
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
    for file in sorted(files):z.write(file,file.relative_to(OUT))
with zipfile.ZipFile(archive)as z:
    assert z.testzip()is None
    assert not any(x.endswith('.npz')for x in z.namelist())
print('PASS:',len(checks),'vector PDFs;',len(files),'ZIP members;',round(archive.stat().st_size/1024**2,2),'MiB; original manuscript unchanged')

