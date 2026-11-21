"""Audit and render the interim comparison at its final physical size."""
from pathlib import Path
import json
from hashlib import file_digest
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream
from PIL import Image

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SNAP=ROOT/'output'/HERE.name/'interim_comparison_01'
def sha(path):
    with Path(path).open('rb') as f:return file_digest(f,'sha256').hexdigest()


def main():
    spec=json.loads((SNAP/'figure_manifest.json').read_text(encoding='utf-8'))
    pdf=Path(spec['pdf']['path']);assert sha(pdf)==spec['pdf']['sha256']
    reader=PdfReader(pdf);assert len(reader.pages)==2
    review=HERE/'interim_review';review.mkdir(exist_ok=True);pages=[]
    with pdfplumber.open(pdf) as document:
        for i,(page,figure) in enumerate(zip(reader.pages,spec['figures'])):
            width=float(page.mediabox.width)*25.4/72;height=float(page.mediabox.height)*25.4/72
            assert abs(width-173.8)<.01 and abs(height-figure['height_mm'])<.01
            fonts=[]
            for value in page['/Resources']['/Font'].get_object().values():
                font=value.get_object();child=font.get('/DescendantFonts',[font])[0].get_object();desc=child['/FontDescriptor'].get_object()
                assert 'Arial' in str(font['/BaseFont']) and '/FontFile2' in desc
                fonts.append(str(font['/BaseFont']))
            sizes=sorted({float(args[1]) for args,op in ContentStream(page['/Contents'],reader).operations if op==b'Tf'})
            assert min(sizes)>=7 and {8.,9.,10.5}.issubset(sizes)
            objects=page['/Resources'].get('/XObject',{});objects=objects.get_object() if hasattr(objects,'get_object') else objects
            assert not [v for v in objects.values() if v.get_object().get('/Subtype')=='/Image']
            pg=document.pages[i];assert not [c for c in pg.chars if c['x0']<-.1 or c['x1']>pg.width+.1 or c['top']<-.1 or c['bottom']>pg.height+.1]
            pg.to_image(resolution=144).save(review/f'page-{i+1}.png')
            svg=(SNAP/(figure['name']+'.svg')).read_text(encoding='utf-8');assert '<text' in svg and '<image' not in svg
            with Image.open(SNAP/(figure['name']+'.png')) as image:
                assert all(abs(v-500)<.1 for v in image.info['dpi'])
                assert abs(image.width/500*25.4-width)<.1 and abs(image.height/500*25.4-height)<.1
            pages.append(dict(page=i+1,width_mm=width,height_mm=height,fonts=fonts,text_sizes_pt=sizes,raster_images=0,clipped_characters=0))
    (SNAP/'figure_QA.json').write_text(json.dumps(dict(status='numeric_PDF_checks_passed',pdf_sha256=sha(pdf),pages=pages,render_dpi=144,visual_inspection='pending'),indent=2)+'\n',encoding='utf-8')
    print(dict(status='PDF_checks_passed',review=str(review)))


if __name__=='__main__':main()
