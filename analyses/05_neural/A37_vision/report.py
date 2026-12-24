"""Assemble the reviewed A37 text and five unscaled vector figures for the frozen cohort."""
import argparse
from io import BytesIO
from pathlib import Path

import pymupdf as pdf
from matplotlib.font_manager import findfont, FontProperties
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK, SUB, TEAL = '#1C344A', '#455E72', '#00786C'
WIDTH = 173.8 * mm
LEFT = (A4[0] - WIDTH) / 2
PAGES = [
    ('learning',119,'Where did visual learning change the network?',
     'In both R10 networks, the final training phase changed the third convolutional layer (Conv3). The strongest changes occurred in groups that already held most of the incoming weight.',
     'A and B compare each teaching group’s share of the initial weight sum, winner events and total absolute weight change. C and D measure signed changes relative to each group’s own initial weight sum.',
     [('What changed during training?',
       'The recorded training updates altered 252 of 400 Conv3 channels with three choices and 350 with four. Forty channels accounted for 79.39% and 80.78% of all winner events. Conv1 and Conv2 weights stayed fixed in each network. We verified the weights and all 800 channel thresholds.'),
      ('Where the largest changes occurred',
       'The horse group began with 75.20% of the weight mass and accounted for 96.38% of absolute change. For the pear group the corresponding shares were 81.79% and 97.88%. Both groups lost about two thirds of their initial mass. The teaching labels used during training are separate from the response pools on page 3.'),
      ('What the archive supports',
       'The encoder converts grayscale images into ordered ON and OFF events. Two convolution and pooling stages feed Conv3. The archive contains the first event at each of 90,000 Conv3 sites for 1,260 images, across 35 conditions. Full image-by-image response traces for the first two layers are unavailable.'),
      ('Which images were evaluated?',
       'All 108 and 144 evaluation views were separate from training views. The networks had seen other views of all 29 and 39 objects. These data cannot establish generalization to unfamiliar objects.')]),
    ('onset',165,'Degradation reduced and delayed visual responses',
     'As replacement rose from 68% to 92%, the fraction of sites active by bin 5 fell from 46.20% to 17.94% with three choices and from 58.89% to 35.22% with four. The decline held for every object.',
     'A–D average views within each object, then objects equally. E and F follow sites with a unique top category at 68%, separately for each time cutoff. A tie at a later level counts separately from a retained preference.',
     [('Fewer sites responded, even at the end',
       'By bin 30, the active fraction fell from 68.19% to 46.90% and from 76.08% to 65.64%. The peak of newly active sites stayed at bin 4 with three choices and bin 3 with four, while average onset among responding sites shifted later.'),
      ('What happened to the same sites on the same views?',
       'Among sites active at both endpoints on each view, 79.75% and 71.42% responded later on average. Paired onset shifted by 7.27 and 4.12 bins. The average paired shift was positive for every object. Sites silent at either endpoint were excluded from this timing comparison.')]),
    ('pools',161,'How selective were the fixed visual pools?',
     'The three-choice input used 142 memberships across 141 distinct sites. The four-choice input used 798 memberships across 770 sites. A site could contribute to two pools.',
     'A–D show the percentage of each row’s pool active for the category in each column, averaged over all five replacement levels. E and F show pool sizes on the diagonal and shared sites elsewhere. Cell labels give the exact counts.',
     [('The four-choice pools responded strongly to cup images',
       'By bin 5, cup images activated the highest percentage of members in every four-choice pool. Different pool sizes change how these percentages translate to event counts. On cup images, the cup pool averaged about 70 active members, compared with about 49 in the car pool.'),
      ('Overlap and interpretation',
       'One site linked cow and horse with three choices. With four choices, 28 sites served two pools, including nine shared by car and cup. Human choices helped select these populations. Agreement with human responses on these same images is an assessment of fit.')]),
    ('geometry',164,'What did raw visual similarity explain?',
     'Views of the same object tended to evoke more similar patterns than views of different objects. The most similar alternative often differed from the one people chose most often by mistake.',
     'A–D show cosine similarity of binary vectors across all spatial sites. Each eligible object pair carries equal weight within its group. E and F compare the two networks on the same 36 cow images at each level.',
     [('Object identity and category',
       'At bin 5, spatial similarity and wrong-choice frequency correlated at −0.50 and −0.38 after centering across rivals within each target and level. The most similar rival matched the most frequent error in 7 of 14 and 3 of 18 comparisons with unique maxima. The pairs share stimuli and observers.'),
      ('A check with identical images',
       'The file digests matched for 180 cow images. By bin 5, the four-choice network had more active sites on 179 images, with one tie. At 80% replacement the averages were 50.03% versus 41.17%. The networks also differed in training and thresholds, so choice count alone cannot explain the contrast.')]),
    ('evidence',162,'Which evidence reached the decision circuit?',
     'At 101.7 ms, before any recorded choice, stronger degradation was associated with a smaller target advantage in both the sensory input and the Wang populations at the two endpoints.',
     'A and B give the target minus the average rival, weighted equally over objects. A integrates expected source events. B uses the prior 50 ms of population counts. C–F focus on 36 three-choice cow images at 80% replacement, with ten circuit repeats per image.',
     [('Why did Wang choose cow more often?',
       'People chose cow on 50.97% of these trials and Wang on 69.72%. The model chose dog 7.50 percentage points less often and horse 11.25 points less often. The full sensory share for cow was 52.35%, but the share by the first allowed decision time was 58.83%.'),
      ('Evidence available at the decision',
       'At 114.7 ms, 290 of 360 paths reached a decision. The leading input agreed on 288 of these paths. The full presentation includes later evidence. Timing offers a possible explanation for the discrepancy. The recorded paths alone cannot establish causality.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Vision across 35 conditions | R10')
    sheet.setAuthor('MultiChoice_model')

    def line(y, text, size=9.5, color=INK, bold=False, right=False):
        face = 'ArialBold' if bold else 'Arial'
        if pdfmetrics.stringWidth(text, face, size) > WIDTH + 0.01:
            raise ValueError(text)
        sheet.setFont(face, size)
        sheet.setFillColor(HexColor(color))
        draw = sheet.drawRightString if right else sheet.drawString
        draw(LEFT + (WIDTH if right else 0), A4[1] - y*mm, text)

    def para(y, text, size, spacing, color):
        for row in simpleSplit(text, 'Arial', size, WIDTH):
            line(y, row, size, color)
            y += spacing
        return y

    for i, (_, height, title, lead, caption, notes) in enumerate(PAGES, 1):
        line(12, 'VISUAL NETWORK     /     R10', 9, TEAL, True)
        line(12, f'A37       /       {i:02d}   OF   05', 9, SUB, True, True)
        line(23, title, 17, INK, True)
        if para(30.5, lead, 10.8, 4.9, INK) > 45.5:
            raise ValueError('Long lead')
        y = para(51+height, caption, 9, 4, SUB) + 3
        for subheading, text in notes:
            line(y, subheading, 10.2, TEAL, True)
            y = para(y+5, text, 9.6, 4.25, INK) + 3.4
        if y > 285:
            raise ValueError((title, y))
        sheet.setStrokeColor(HexColor('#BCD0D9'))
        sheet.setLineWidth(0.55)
        sheet.line(LEFT, 14*mm, LEFT+WIDTH, 14*mm)
        line(289, 'MultiChoice_model    /    Frozen visual network', 8, SUB)
        line(289, f'Figure {i}     •     173.8 × {height} mm', 8, SUB, right=True)
        sheet.showPage()
    sheet.save()
    return stream.getvalue()


def main(source, output):
    with pdf.open(stream=make_text(), filetype='pdf') as report:
        report.set_toc([[1, row[2], i] for i, row in enumerate(PAGES, 1)])
        for i, (key, height, *_) in enumerate(PAGES):
            with pdf.open(source / (key + '.pdf')) as fig:
                box = pdf.Rect(LEFT, 45*mm, LEFT+WIDTH, (45+height)*mm)
                if len(fig) != 1 or fig[0].get_images() or any(
                    abs(a-b) > 0.01 for a, b in zip(fig[0].rect, pdf.Rect(0,0,WIDTH,height*mm))
                ):
                    raise ValueError('Unexpected figure format or size for ' + key)
                page = report[i]
                page.show_pdf_page(box, fig, 0)
                # The assembler generates random names for embedded pages. Each text
                # page has a single figure, so give it a stable name for byte checks.
                [(xref, name)] = [(x, n) for x, n, parent, _ in page.get_xobjects() if parent == 0]
                stream = page.get_contents()[-1]
                content = report.xref_stream(stream)
                old = b'/' + name.encode('ascii') + b' Do'
                if content.count(old) != 1:
                    raise ValueError('Unexpected figure placement')
                report.update_stream(stream, content.replace(old, b'/Fig Do'))
                report.xref_set_key(page.xref, 'Resources/XObject', f'<< /Fig {xref} 0 R >>')
        report.set_metadata(dict(title='Vision across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Conv3 and early circuit activity'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
