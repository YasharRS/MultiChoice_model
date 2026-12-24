"""Build the six-page A44 report from the six vector PDFs at native size."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'05_neural'))
from A38_transfer.report import (BytesIO, pdf, findfont, FontProperties, HexColor, A4,
                                 mm, simpleSplit, pdfmetrics, TTFont, Canvas, INK, SUB,
                                 TEAL, WIDTH, LEFT)


PAGES = [
    ('primary_effects',164,'Where did Wang improve on a simple accumulator?',
     'Two of six adjusted comparisons favored Wang. It assigned lower loss to human choices in the three-choice task and came closer to the human spread of correct departure times in the four-choice task. The other four results remained uncertain.',
     'Positive values favor Wang. For timing, subtract the absolute Wang error from the absolute accumulator error relative to people. The upper bar is a pointwise 95% interval. The lower bar uses a Bonferroni adjustment across six comparisons (99.17% per interval).',
     [('A common input and different decisions',
       'Both systems received the same Conv3 rates. They differed in spike realizations, internal dynamics, stopping rules and tuning. We varied participants and objects together for both systems and independently resampled model repeats in 50,000 draws per task.'),
      ('A narrower gap still leaves a large discrepancy',
       'In four choices, correct departure times spanned 403.91 ms in humans, 143.93 ms in Wang and 88.07 ms in the accumulator. The 55.86 ms reduction in absolute error concerns the 90th minus 10th percentile within each participant or repeat.')]),
    ('choice_patterns',164,'Choice differences changed with degradation',
     'With images and predictions fixed, Wang had lower mean Brier loss for every participant. Paired tests gave t(19) = 11.40 and 8.96. Both Holm-adjusted p values were below 0.001.',
     'Horizontal axes show foreground replacement (%). Dotted lines in A and B show uniform choice. In C and D, points give paired differences with unadjusted 95% intervals. Filled points passed both adjusted tests. E and F split the image-weighted difference into two additive terms.',
     [('Which levels differed?',
       'The interactions gave F(3.13, 59.56) = 8.63 and F(2.95, 55.97) = 92.49, both adjusted p < 0.001. All five three-choice levels and only 86% and 92% in four choices favored Wang after Holm adjustment across the ten paired comparisons.'),
      ('What changed in the scores?',
       'In three choices, 0.0496 of the 0.0594 reduction in Brier loss came from less concentrated predictions. The remaining 0.0098 came from assigning more probability to human choices. Both models still scored worse than uniform choice in that task.')]),
    ('condition_grid',164,'What the 35 conditions reveal',
     'Wang had lower choice loss in 11 of 15 three-choice and 10 of 20 four-choice conditions. At 92% replacement its loss was lower in all seven categories. Several easier conditions favored the accumulator.',
     'A and B show the image-weighted Brier difference, accumulator minus Wang. Teal favors Wang. Each cell contains 36 images. C and D average category times for resolved decisions. E and F show timeout percentages over all paths at each level.',
     [('A change in which paths count',
       'Wang and the accumulator timed out on 147 and 181 of 5,400 three-choice paths, and 256 and 329 of 7,200 four-choice paths. Brier scores include timeouts. Among the 673 four-choice images resolved on every repeat by both models, the difference reversed to −0.0088.'),
      ('Slowing and uncertainty',
       'In four choices, people slowed by 168.67 ms, Wang by 122.16 ms and the accumulator by 86.64 ms. The 35.52 ms advantage for Wang had a positive pointwise interval, but its adjusted interval ranged from −26.41 to +72.75 ms.')]),
    ('competition',164,'Early competition tracked decision timing',
     'When two four-choice repeats selected the same option at different times, the faster repeat more often showed the larger early lead. Concordance rose from 53.56% at input onset to 60.18% before any recorded choice.',
     'The lines show concordance for paired responses to the same image. Ties in neural differences receive half credit. Shading gives pointwise 95% ranges varying objects and repeats. E and F compare changes over 35 ms in percentage points (pp) under two resampling schemes.',
     [('Why the timing comparison matters',
       'The four-choice timing contrast included 29,735 pairs on 706 images. Its increase was 6.62 pp [4.21, 8.92]. The corresponding three-choice range included zero. Pairs share paths and contribute to a common resampling scheme.'),
      ('How much can early activity tell us?',
       'Only 60 and 47 images yielded pairs with different choices. Both change intervals for choice spanned zero when objects varied. Outcomes defined the pairs retrospectively, so these associations cannot establish independent prediction or a causal mechanism.')]),
    ('comparators',164,'Agreement depends on the reference',
     'The raw condition profiles showed positive correlations between Wang and human behavior. Once the mean at each replacement level was removed, all six resampling ranges included zero. The category pattern remains uncertain.',
     'A and B compare raw Pearson correlations with results after removing level means or both level and category effects. C–F show the mean absolute error of the other 19 observers minus Wang’s error for each individual, averaged over people. Whiskers show pointwise 95% ranges.',
     [('A simple reference for accuracy',
       'Predicting human accuracy from the other categories at the same level produced 2.36 and 1.44 pp more mean absolute error than Wang. Both intervals crossed zero with objects, participants and repeats varied together.'),
      ('Comparing people with their peers',
       'For centered confidence profiles, the other observers had smaller errors for 16 of 20 people in each task. Only the human benchmark excluded the evaluated person. Human behavior informed the original network selection.')]),
    ('prediction',164,'What did early activity add to prediction?',
     'For three-choice confidence, visual and input features reduced mean squared error by 11.27% relative to category and replacement means. Adding early Wang activity gave a 10.86% reduction. Its separate contribution remained uncertain.',
     'The prediction analysis held out complete objects. A–D show gains relative to the condition baseline. E and F isolate the added gain from Wang activity in the same units. Bars show pointwise 95% jackknife intervals with refitting. The last row uses a different scale.',
     [('A finding sensitive to the uncertainty calculation',
       'The 10.86% gain was positive in 100 alternative object splits, but its interval ranged from −0.42% to 22.14% after deletion and refitting. The six incremental Wang intervals all included zero. The splits reuse the same sample.'),
      ('Scope for the paper',
       'The strongest claims concern two relative improvements in these fitted tasks. We selected the outcomes after seeing their summaries. The published three-choice coverage failure stands. Generalization and a unique role for recurrence remain open.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Wang and a simple accumulator | R10')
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
        line(12, 'MODEL COMPARISON     /     R10', 9, TEAL, True)
        line(12, f'A44       /       {i:02d}   OF   06', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Decision models and human behavior', 8, SUB)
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
        report.set_metadata(dict(title='Wang and a simple accumulator | R10',
                                 author='MultiChoice_model', subject='Six paired comparisons in the R10 tasks'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
