"""Assemble the reviewed A38 text and five unscaled vector figures for the frozen cohort."""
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
    ('rates',164,'How did the visual input reach Wang?',
     'Degradation delayed the first input and the peak rate for the correct option. From 68% to 92% replacement, the mean peak time moved from 44 to 126 ms after input onset with three choices and from 72 to 162 ms with four.',
     'A–D show the mean rate per selective neuron. For each image and bin we identified the strongest rival before averaging. Shading marks the first 35 ms of input. Note the different rate scales by row. E and F average the onset and peak times measured separately on each image.',
     [('From visual events to an input rate',
       'Each selected Conv3 site contributes one event per membership when it first fires. A softmax of cumulative counts allocates new events among options. The system scales this allocation by a fixed gain and divides by the bin duration. With no new events, the sensory input is silent.'),
      ('What we verified',
       'Across 1,260 images, 35 conditions and ten circuit repeats, we checked 1,350,000 rate values and all 110 batch schedules. Delivery spans 66.7 to 566.7 ms on the circuit clock. The curves show expected input rates, including the portion that can follow a decision.')]),
    ('margins',161,'The strongest rival can change the conclusion',
     'In the four-choice task at 92% replacement, the correct option had a small early advantage over the average rival (+0.11 expected events). Against the strongest rival on each image, that advantage became a deficit (−0.21).',
     'A–D subtract rival input from target input over the first 35 ms. Positive values favor the target. Each entry averages 36 images. Teal indicates positive differences and rust negative differences. E and F show accumulation by option, with the same 35 ms shaded.',
     [('Cow at 80% replacement',
       'The cow input led on 22 of 36 images at 101.7 ms. At the first allowed three-choice decision time, 114.7 ms, it led on 25. At that gate, 290 of 360 paths reached a decision. Subsequent evidence cannot explain those decisions.'),
      ('Cup at 92% replacement',
       'Cup led on only 5 of 36 images at 101.7 ms. A rival led on 30, with one tie. Of the 306 paths that reached a decision, 168 shifted from a rival lead at that cutoff to a cup lead by the decision. Wang chose cup on 165 of those 168 paths. We selected this example after inspecting the conditions.')]),
    ('shape',160,'An instantaneous lead need not last',
     'In every active bin, the highest rate went to the option or options with the largest cumulative Conv3 count. Over the full presentation, the final count leader and the integrated input leader sometimes differed.',
     'A and B cover the 500 ms input window. C–E use all active image–bin combinations. In C, one option receives at least 95% of the current rate. D counts the subset where a rival receives that share. F compares only images with two uniquely defined leaders.',
     [('Why the leaders can differ',
       'A positive scale and softmax preserve rank within an active bin. Accumulation across bins gives more weight to intervals with more new events. The two leaders differed on 117 of 510 eligible images with three choices (22.94%) and 57 of 704 with four (8.10%). The remaining 30 and 16 images had tied final counts.'),
      ('When a rival dominated',
       'The fraction of active bins giving at least 95% of the rate to a rival rose from 17.51% to 27.32% and from 2.48% to 17.85%. These are shares of input. They do not measure how often the circuit chose a rival. No rate reached the per-tick probability ceiling.')]),
    ('exposure',163,'How much input arrived before choice?',
     'By the recorded decision, Wang had received an average of 34.38% of the scheduled input with three choices and 42.02% with four. The leading input then matched 97.37% and 98.69% of choices.',
     'Only resolved paths enter this figure. B–D show pointwise 95% intervals from 10,000 whole-repeat resamples. E and F compare two fixed cutoffs, the earliest decision across repeats of each image, and the decision on each path. The clock starts before delivery at 66.7 ms.',
     [('What was available before choice?',
       'At the shared 101.7 ms boundary, input agreed with 75.23% and 58.32% of eventual decisions. Agreement depends on the cutoff. The circuit itself sets the decision time, so agreement measured up to that time is descriptive. The full presentation serves only as a reference for the exposure fraction.'),
      ('Which paths contributed?',
       'Across ten repeats, 5,253 of 5,400 and 6,944 of 7,200 paths produced choices. At the decision, the same wrong option led the input in 1,850 of 1,914 and 866 of 941 errors. The 147 and 256 unresolved paths remain in the overall choice denominators.')]),
    ('rivals',165,'Rival input tracked Wang errors more closely',
     'Within the same target, rival and replacement level, early rival advantage correlated with choosing that rival at 0.432 and 0.210 in Wang. The corresponding human correlations were 0.020 and 0.066.',
     'A–D give means in ten groups ordered by rival minus target input through 101.7 ms. Panel scales differ. C and D center both axes within conditions. E and F give Wang correlations for each target row and rival column. All correlations use the original observations before grouping.',
     [('One observation per image and rival',
       'Each image contributes one choice fraction for each wrong option in each population. Human fractions use eligible observers. Wang fractions use all ten paths, including unresolved paths. This gives 1,080 and 2,160 image–rival pairs. Reversing the direction can change the association.'),
      ('Limits on interpretation',
       'Human choices helped select the visual pools. Some three-choice images may have been exchanged within category during assignment. These are fitted-data associations. They cannot show which signals people used or whether the relationship generalizes to new objects.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Conv3 to Wang across 35 conditions | R10')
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
        line(12, 'SENSORY INPUT     /     R10', 9, TEAL, True)
        line(12, f'A38       /       {i:02d}   OF   05', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Conv3 to Wang', 8, SUB)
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
        report.set_metadata(dict(title='Conv3 to Wang across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Sensory evidence and decision timing'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
