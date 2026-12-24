"""Illustrated A43 report. Place each embedded-font figure at its native size."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'05_neural'))
from A38_transfer.report import (BytesIO, pdf, findfont, FontProperties, HexColor, A4,
                                 mm, simpleSplit, pdfmetrics, TTFont, Canvas, INK, SUB,
                                 TEAL, WIDTH, LEFT)

PAGES = [
    ('behavior',164,'Where does R10 track human behavior?',
     'As foreground replacement increased, accuracy fell, departure time rose and confidence declined in both human and model condition averages. The direction matched at all 24 adjacent steps. The size of the changes differed, especially for three-choice timing.',
     'Each point averages category means equally. Accuracy includes all paths, time uses resolved decisions and confidence uses eligible reports. Departure denotes the first cursor exit in people and the mapped decision time in Wang. Horizontal axes give foreground replacement percentage.',
     [('Agreement depends on aggregation',
       'We compared 25,109 eligible trials from 20 people per task with 12,600 paths on 1,260 images. Across individual categories the direction matched at 79 of 84 steps. There were four reversals and one model tie. Adjacent comparisons share data.'),
      ('How stable is the complete pattern?',
       'When people, objects and repeats were resampled together, all 12 steps agreed in 18.4% of three-choice draws and 60.6% of four-choice draws. Median counts were 11 and 12. The overall trend is a more defensible claim than agreement at every step in a new sample.')]),
    ('stages',164,'How did degradation affect target evidence?',
     'At 92% replacement fewer Conv3 sites responded early on every object. The integrated target advantage weakened. By 101.7 ms the mean difference in spike share between the target and the strongest rival was negative in both fitted circuits at 92%.',
     'All panels weight physical objects equally within task. A and B count sites by visual bin five. C and D integrate the first 35 ms of sensory rates per option source. E and F compare selective spike shares in the trailing 50 ms in percentage points (pp). The strongest rival is chosen separately for each signal.',
     [('Three measurements on two clocks',
       'The visual bin-five summary describes the representation. Only the first three delivery bins had begun by 101.7 ms on the circuit clock. The target minus rival input changed by −1.66 and −2.49 expected events. Bin five therefore includes visual events unavailable at that circuit time.'),
      ('How strong is the population result?',
       'The target advantage changed by −12.12 pp [−21.15, −3.24] and −14.80 pp [−19.19, −10.24] across replacement endpoints. These pointwise intervals resample objects. The measurements describe the fitted network. They cannot establish mediation, human neural activity or the necessity of recurrence.')]),
    ('formation',164,'The decision rule constrains the time course',
     'In the three-choice task, people slowed by 171.89 ms and Wang by 46.25 ms. Their overall mean departure times differed by only 0.34 ms. The first permitted departure already lay above seven of the 15 human condition means.',
     'A and B use resolved paths. C and D show two subsets of errors. In the first, the chosen rival led in counts, integrated input and 50 ms activity. In the second (*), counts favored the target while input favored that rival. E and F show total changes and two components of the model change.',
     [('Two distinct constraints',
       'In three choices, 3,704 of 5,253 decisions occurred at gate opening. The entire slowdown came from waiting for a sufficient lead. In four choices, 119.18 of 122.16 ms came from waiting for rate. A further 0.05 ms came from the gap and 2.93 ms from retries. The fitted constant time offsets cancel.'),
      ('A crossing is selected by the circuit',
       'Integrated input agreed with most recorded choices at decision. Only 34.38% and 42.02% of scheduled input had arrived on average. Shifting input by 16.7 ms while freezing choices and spikes reversed the ordering in C and D for three-way agreement. These counts cannot identify a cause of error.')]),
    ('resolution',164,'What do condition averages conceal?',
     'Accuracy ranks across conditions correlated at 0.75 and 0.92. After removing condition means, image correlations were −0.004 and 0.265. Correct and incorrect responses also differed in their timing and confidence distributions.',
     'A and B compare condition ranks with ranks of centered image estimates. Whiskers resample objects for the latter only. C and D average within-person and within-repeat widths between the 10th and 90th percentiles. E and F pair correct and incorrect confidence means within contributing units.',
     [('A difference in spread survives any constant time shift',
       'The central 80% of correct response times spanned 643 and 404 ms in people but only 14 and 144 ms in Wang. Model minus human differences were −629 ms [−785, −487] and −260 ms [−334, −193] with the images held fixed. Participants and stochastic repeats represent different sources of variation.'),
      ('Confidence on errors',
       'Correct minus error confidence contrasts were smaller in Wang by 9.95 and 18.63 points. Within-condition discrimination also fell in four choices, with an AUROC2 difference of −0.128 [−0.171, −0.076]. The corresponding three-choice difference was −0.008 [−0.038, 0.023].')]),
    ('intervals',164,'Which comparisons support the main conclusion?',
     'The three-choice shortfall in slowing and the smaller decline in confidence remained visible after varying the objects. The four-choice accuracy difference was sensitive to object composition. These intervals concern changes between endpoints.',
     'Each point subtracts the human change from the Wang change, using 92% minus 68% replacement. The fixed-image analysis resamples people and repeats. The joint analysis also resamples objects within category. Bars give pointwise 95% percentile intervals. The vertical line is zero difference.',
     [('Repeat stability and object sensitivity',
       'All 1,023 subsets of recorded repeats per task kept both primary point errors below their numerical references. Joint resampling kept both inside in 34.24% and 50.90% of draws. These frequencies describe the fitted data and cannot estimate the chance of success on new stimuli.'),
      ('Scope for the paper',
       'The original three-choice run missed its confidence coverage requirement. The four-choice run met its protocol. Human responses informed model selection. The evidence supports a description of how these fitted circuits reproduce and miss aspects of behavior. Independent prediction and causal attribution remain open.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('From vision to behavior across 35 conditions | R10')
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
        line(12, 'PAPER SYNTHESIS     /     R10', 9, TEAL, True)
        line(12, f'A43       /       {i:02d}   OF   05', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    From vision to behavior', 8, SUB)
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
        report.set_metadata(dict(title='From vision to behavior across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Synthesis of the seven R10 analyses'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
