"""Assemble the reviewed A36 text and four unscaled vector figures for the frozen cohort."""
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
    ('profiles', 165, 'How image degradation changed behavior',
     'As foreground replacement rose from 68% to 92%, accuracy fell by 26.63 percentage points with three choices and 28.34 with four. Participants also took longer to move and reported less confidence.',
     'Colored lines show the 35 category-by-replacement conditions. Dashed lines give equally weighted category means. Shading shows pointwise 95% intervals from 10,000 participant bootstrap samples.',
     [('Departure and confidence',
       'Mean time to leave the central region increased by 172 and 169 ms in the three- and four-choice tasks. Mean confidence fell by 32.37 and 19.12 points on a 0–100 scale. At every step, average accuracy and confidence fell while departure time rose.'),
      ('What the averages cover',
       'Each task had 20 participants. Accuracy and departure pool eligible trials within each condition. Confidence gives each participant equal weight. The two tasks used different sets of images and categories, which limits conclusions about the number of choices.')]),
    ('choices', 152, 'Which alternatives did people choose?',
     'At 80% replacement in the three-choice task, participants answered correctly on 367 of 720 cow trials. When they missed a cow, they chose horse 191 times and dog 162 times.',
     'In A and B, each row is the category shown and each column is a response. Values are percentages of all retained trials in the row. In C and D, the plotted difference is response frequency minus presentation frequency in percentage points (pp).',
     [('Two ways to count errors',
       'Horse accounted for 26.53% of all responses to cows at 80% replacement and 54.11% of the 353 errors on those trials. For a comparison with the model, retain all three counts. A single accuracy value leaves the split between the two wrong choices unknown.'),
      ('Directional errors',
       'With four choices at 92% replacement, 18.54% of cow trials drew a cup response and 10.67% of cup trials drew a cow response. The difference was 7.87 pp (pointwise 95% interval 0.72 to 14.76). This example was selected from 45 comparisons without a multiplicity adjustment.'),
      ('Variation across categories',
       'The largest observed accuracy loss occurred for dog with three choices and cow with four. Only the three-choice analysis showed evidence of a category-by-replacement interaction for accuracy.')]),
    ('timing_confidence', 165, 'Timing and confidence both tracked errors',
     'Within the same person, category and replacement level, the slowest fifth of departures had lower accuracy than the fastest fifth. The average gaps were 18.14 and 20.54 percentage points.',
     'A shows mean participant percentiles. Departure quintiles are computed within person and condition. Confidence quintiles use each person’s eligible reports across conditions. Bars give pointwise 95% participant bootstrap intervals (10,000 draws for C and E, 4,000 for B, D and F).',
     [('Exploratory finding in panel E',
       'At 92% versus 68%, the slowest-minus-fastest gap narrowed by 16.19 pp with three choices and widened by 13.21 pp with four. We selected this contrast after viewing the curves. These within-task comparisons cannot establish that taking longer causes errors.'),
      ('How well did confidence distinguish correct choices from errors?',
       'Within conditions, the probability of rating a correct response above an error, counting a tie as half, averaged 0.629 and 0.796 (AUROC2). The estimate requires both outcomes. At 68% replacement, only 3 of 20 people had both outcomes for car images.')]),
    ('blocks', 139, 'Accuracy rose across blocks',
     'From the first block to the third, mean accuracy increased by 8.03 percentage points with three choices and 4.41 with four. Cursor departure became faster by 116 and 161 ms, respectively.',
     'Left panels give means across participants after balancing conditions, with one standard error on each side. Right panels summarize the 20 participant means per task. Dots mark medians, thick bars span the middle 50%, and thin lines span the 10th to 90th percentiles.',
     [('Image order matters',
       'Participants shared 10 distinct image sequences with three choices and 12 with four. Giving each sequence equal weight reduced the accuracy gains to 5.21 and 2.98 pp. Image order, practice and fatigue remain difficult to separate. Some three-choice images may have been exchanged within category during assignment.'),
      ('Trial eligibility',
       'The DT3 rule excluded unusually long departures within a participant. It retained 10,785 of 10,800 trials with three choices and 14,324 of 14,400 with four. The additional C1 image screen removed the 22.5% of images with the highest confidence variance, leaving 8,350 and 11,117 confidence reports.'),
      ('How much did the confidence screen matter?',
       'Without C1, confidence still fell by 30.61 and 24.03 points from 68% to 92%. With C1, the drops were 32.37 and 19.12 points. At 92%, only 57 of 144 four-choice images passed C1. The software version used to score the three-choice confidence ring remains uncertain, which limits interpretation of absolute scores.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Human behavior across 35 conditions | R10')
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
        line(12, 'HUMAN BEHAVIOR     /     R10', 9, TEAL, True)
        line(12, f'A36       /       {i:02d}   OF   04', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Human data only', 8, SUB)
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
        report.set_metadata(dict(title='Human behavior across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Human data from two choice tasks'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
