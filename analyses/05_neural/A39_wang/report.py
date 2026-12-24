"""Illustrated A39 report. Place each embedded-font figure at its native size."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from A38_transfer.report import (BytesIO, pdf, findfont, FontProperties, HexColor, A4,
                                 mm, simpleSplit, pdfmetrics, TTFont, Canvas, INK, SUB,
                                 TEAL, WIDTH, LEFT)

PAGES = [
    ('competition',164,'When does the target pull ahead?',
     'By 35 ms after input onset, the target outpaced the strongest rival on average at 68% replacement. At 92%, the strongest rival fired faster in the four-choice task. In both tasks the average target share fell below the strongest rival’s share.',
     'A–D show mean spikes per neuron per second in trailing 50 ms windows. For each path we selected the most active rival at each time. E and F show differences in shares of all selective spikes at 101.7 ms on the circuit clock. Positive values favor the target.',
     [('A common interval before every choice',
       'Input began at 66.7 ms. We compared 5,400 three-choice and 7,200 four-choice paths through 101.7 ms, including 403 paths that never reached a decision. Each image contributed ten repeats. The earliest crossings occurred at 114.7 and 102.9 ms.'),
      ('Why use two measures of competition?',
       'At 92% with three choices, the target fired 0.32 Hz faster than its strongest rival on average, yet its mean share was 2.02 points lower. A difference in Hz gives high-activity paths more influence. Each share difference divides by that path’s total activity first.')]),
    ('conditions',164,'Which conditions challenged the circuit?',
     'The pattern depended on the category. At 92% replacement in the four-choice task, the largest early target deficit occurred for cup. Cow produced the most timeouts, with 109 of 360 paths unresolved.',
     'Each cell contains 36 images and ten repeats per image. A and B show target minus strongest rival in share points at 101.7 ms. C and D show how often the unique leader then matched the recorded choice among resolved paths. E and F use all paths. Darker shading indicates larger magnitudes within rows of panels.',
     [('Cup at 92% replacement',
       'A rival led at 101.7 ms on 283 of 360 paths. Of those, 174 eventually chose cup. In 173 of these 174, integrated visual input favored cup by the time of choice. A delayed target lead can accompany a change in the arriving evidence.'),
      ('Cow at 80% replacement',
       'In the three-choice task 195 paths had an early cow lead and 251 chose cow. Of 152 paths with an early rival lead, 83 reached a correct choice. Conversely, 38 with a cow lead ended in error. Both category examples follow the earlier transfer analysis.')]),
    ('formation',164,'How did the chosen population separate?',
     'The chosen pool increasingly led as the decision approached. At the crossing, its average lead over the strongest other pool was 9.44 Hz on correct paths and 4.22 Hz on errors with three choices. With four choices the leads were 31.30 and 18.84 Hz.',
     'Time zero is each path’s recorded decision. A–D show the mean of the rates computed for each path using the same trailing 50 ms window. E and F show percentages within each outcome group. A tie gives no unique leader. The chosen and target populations coincide on correct trials.',
     [('How long had the chosen pool led?',
       'The chosen pool led at the crossing on 5,132 of 5,253 and 6,874 of 6,944 resolved paths. Among those matches, the median uninterrupted lead spanned 22 ms with three choices and at least 50 ms with four. The lookback ended at 50 ms.'),
      ('How to read the curves',
       'The recorded choice determines alignment and selects the pool. These averages describe activity around a known event. The two native decision rules use different windows. A shared 50 ms measure allows the leading pool to differ from the option selected by the rule.')]),
    ('readout',164,'What delayed or prevented a choice?',
     'In the three-choice task, every path passed the rate test as soon as the gate opened. The gap over the runner-up determined the wait. With four choices, most of the time after the gate elapsed before any pool exceeded the rate threshold.',
     'A and B sample the fraction decided every 5 ms. C and D separate mean crossing time among resolved paths into successive intervals. The four-choice delay for gap and retry averaged 0.81 ms. E and F classify timeouts under the original task deadlines.',
     [('Three choices',
       'A 20 ms window and a gap above 2 Hz allowed 3,704 choices at the first permitted tick, 114.7 ms. This was 70.51% of recorded choices, including 1,122 errors. All 147 timeouts fell short of the gap through 566.7 ms.'),
      ('Four choices',
       'A 195 ms window and a 12 ms dwell applied. Of 256 timeouts, 244 failed to exceed 5 Hz and 12 lacked a sustained lead. Of 321 decisions after an interrupted first qualifying run, 114 selected a different option from that first leader. In 100 the target replaced a rival.')]),
    ('repeats',164,'When did identical images yield different choices?',
     'Among pairs of repeats that both reached a decision, different choices occurred in 4.07% of pairs with three choices and 2.36% with four. The pairs that disagreed came from 60 of 540 and 47 of 720 images.',
     'A and B match the category, replacement level and repeat pair. C–F use identical images. A positive comparison scores one, an equal difference scores half and a negative comparison scores zero. Bands show pointwise 95% intervals from 10,000 whole-repeat resamples.',
     [('Different choices on the same image',
       'For repeats choosing A and B, we asked whether the A minus B spike count was larger when A won. By 101.7 ms the score reached 64.22% across 953 pairs and 68.22% across 730 pairs. The gains from input onset were 9.39 and 10.00 percentage points.'),
      ('Different times for the same choice',
       'For repeats with unequal crossing times, the faster path tended to have the larger early chosen-pool lead. Scores reached 54.96% and 60.18%. These selected pairs share paths and part of the reader history. The scores describe associations within the fitted system.')]),
    ('postchoice',164,'After an error, which population led?',
     'At 100 ms after an incorrect choice, the target led on 347 of 1,914 three-choice errors and 471 of 941 four-choice errors. Some target populations already led at the crossing under the common 50 ms measure.',
     'A and B include all errors. C and D use separate denominators for each outcome. E and F include only errors with the chosen pool leading at the crossing. Bars group paths by the leader of additional input from the crossing to the indicated time. Counts give target leads over eligible paths.',
     [('Following the change on individual paths',
       'On 333 of 1,869 eligible three-choice errors and 421 of 885 four-choice errors, the target led 100 ms later. In the four-choice task all 421 occurred among 585 paths where the additional input favored the target. No such reversal occurred among the remaining 300 paths.'),
      ('What the comparison can establish',
       'The two input groups shared only four images with three choices and six with four. New evidence and measured activity overlap in time. The original choice remained fixed. This comparison cannot isolate a causal contribution of recurrent circuitry or establish a behavioral revision.')]),
    ('persistence',164,'Did the lead persist after the input ended?',
     'On paths with a gap above 10 Hz at input offset, the same pool still led by more than 10 Hz at the last sample on 3,403 of 3,464 three-choice paths and all 6,492 four-choice paths. A large lead could favor a rival.',
     'A and B include activity following decisions during the presentation. C and D show the mean gap between the two highest rates at eight samples from 566.7 to 2,999.9 ms, grouped by eventual outcome. E and F show the percentage of all paths with a final gap above 10 Hz.',
     [('Two different clocks',
       'Both networks continued firing after sensory delivery stopped. The three-choice reader closed at 566.7 ms. The four-choice reader continued to 2,999.9 ms, with 49 choices after offset. All decisions were kept at their original times.'),
      ('What the archive records',
       'The 10 Hz cutoff is descriptive. We repeated the comparison at 5 and 15 Hz. The archive contains spike counts for selective populations. Direct attribution to inhibition, NMDA currents or individual neurons would require additional measurements or controlled interventions.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Wang population dynamics across 35 conditions | R10')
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
        line(12, 'WANG DYNAMICS     /     R10', 9, TEAL, True)
        line(12, f'A39       /       {i:02d}   OF   07', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Wang population dynamics', 8, SUB)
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
        report.set_metadata(dict(title='Wang population dynamics across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Population competition and decision formation'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
