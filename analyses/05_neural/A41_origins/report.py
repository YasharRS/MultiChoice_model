"""Illustrated A41 report. Place each embedded-font figure at its native size."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from A38_transfer.report import (BytesIO, pdf, findfont, FontProperties, HexColor, A4,
                                 mm, simpleSplit, pdfmetrics, TTFont, Canvas, INK, SUB,
                                 TEAL, WIDTH, LEFT)

PAGES = [
    ('routes',164,'Where was the wrong option already leading?',
     'At decision, the chosen rival led in Conv3 counts, integrated input and recent Wang activity on 1,641 of 1,914 wrong three-choice decisions (85.7%). With four choices the same pattern appeared on 433 of 941 errors (46.0%).',
     'A and B compare two common clock times with each path’s own decision. C and D classify errors by consecutive matches working back from the readout. E and F vary the trailing spike window in ms. The horizontal axis uses equally spaced labels for the five settings.',
     [('Reading the four groups',
       'All three measures agreed, or the last two agreed after a different count leader or tie. The pool group requires a match only in 50 ms activity after a mismatch in integrated input. Readout means the 50 ms leader differed or tied. Earlier leaders are unrestricted in these last two groups.'),
      ('What a match establishes',
       'Integrated input alone favored the chosen rival in 96.7% and 92.0% of errors. The circuit sets its own stopping time. At 101.7 ms, before every choice, only 703 and 253 errors showed agreement across all three signals. The snapshots cannot establish which mechanism caused an error.')]),
    ('histories',164,'When the count leader differs from the input leader',
     'In 82 and 334 errors, the latest Conv3 count favored the target while cumulative input still favored the chosen rival. The final uninterrupted target lead had lasted a median of just 14.7 and 9.95 ms of input time.',
     'All panels compare errors with integrated input favoring the chosen rival. A and B show the leader of input added since choice. C and D show the trailing 50 ms population leader. E and F average within each image represented in both groups. Horizontal axes show time after choice in ms.',
     [('Evidence kept arriving',
       'At +100 ms, the target led in 60/82 and 267/334 paths with a target count lead, compared with 242/1,662 and 109/437 with a rival count lead. All 60 and 267 also received more new input for the target than for any other option. The recorded decisions remained fixed.'),
      ('How much depends on the images?',
       'The pooled differences were +58.6 and +55.0 percentage points. Comparing only the same 13 and 17 images gave −9.3 and +8.0 points. Even there the four-choice groups differed by 188 ms in mean crossing time. Image composition and timing limit any interpretation of the pooled contrast.')]),
    ('alternatives',164,'Which rivals attracted the wrong choices?',
     'The most frequent four-choice error was choosing cow on a pear image. Of 205 such decisions, 109 occurred when the latest count favored pear while the integrated input favored cow. The three signals agreed on cow in 57.',
     'Rows identify the target and columns the chosen alternative. Counts sum across the five replacement levels. C and D count errors with all three signals favoring that rival. E and F require target-leading counts and rival-leading integrated input. These subsets leave other errors unclassified here.',
     [('A different pattern with three choices',
       'Horse accounted for 410 incorrect choices on cow images. All three signals favored horse at the decision in 380 of them. Only 11 combined a cow lead in Conv3 counts with a horse lead in integrated input. Each target category contributed 1,800 paths.'),
      ('Did people choose the same rival?',
       'For each error we measured the human frequency of that option on the same image. The averages were 21.1% and 9.3% across all errors. With a target count lead but rival input lead they were 22.9% and 6.0%. Recurrent errors on one image give that image more weight.')]),
    ('conditions',164,'Wrong decisions and missing decisions differ',
     'Four-choice cow at 92% replacement produced 58 wrong choices and 109 timeouts. At the same replacement level, cup produced 91 wrong choices and 54 timeouts. The larger accuracy shortfall occurred for cup.',
     'Each cell contains 36 images with ten paths each. The horizontal axes give foreground replacement percentages. A–D show counts out of 360. E and F subtract the pooled human accuracy from Wang accuracy in percentage points. Teal indicates a positive difference and orange a negative one.',
     [('Which criterion failed?',
       'All 147 three-choice timeouts passed the rate requirement but never met the gap requirement at an eligible time. In four choices, 244 of 256 never met the rate threshold and 12 fell short of the dwell requirement. Cow at 92% alone accounted for 105 and four of those cases.'),
      ('How much evidence was available?',
       'In the first 35 ms of delivery the mean expected input on unresolved paths was 0.56 and 0.51 events, versus 6.55 and 3.57 on correct paths. Even so, full input favored the target on 33 and 135 timeouts. No time or rival was imputed for these paths.')]),
    ('balance',164,'Why can mean accuracy look close?',
     'The mean accuracy gaps of +3.82 and −0.54 percentage points hide opposing discrepancies. Wang often chose the target on images where people made errors. Wrong decisions and timeouts offset that advantage.',
     'A and B show mean absolute distances across conditions for final counts, full input, input retained after timeouts, input at decision, 50 ms activity, native activity and choices. C–F use replacement percentage on the horizontal axis. E and F include a small human weighting adjustment.',
     [('How a signed gap balances',
       'For each path we paired its outcome with the fractions of human answers to that image. In four choices the correct contribution was +10.84 points, rival choices contributed −9.22, timeouts −2.13 and weighting −0.03. Cow at 92% lost 16.23 points to timeouts alone.'),
      ('Why the first panels are descriptive',
       'Human choices informed visual selection. Full input can include evidence delivered after a recorded decision. The intermediate shares measure activity assigned to the target. Only the final bar uses actual decisions. The successive differences depend on the chosen order of comparison.')]),
    ('distribution',164,'Which distribution resembles human choices?',
     'Choice frequencies were more concentrated than activity shares in the actual decision windows. Their Brier score was higher in 15 of 15 three-choice and 16 of 20 four-choice conditions. Higher scores indicate poorer agreement with people.',
     'A and B average scores equally over images. Whiskers show pointwise 95% object intervals. The dashed reference assigns equal probability to named options. C–F use replacement percentage. The Brier change equals the concentration change minus the alignment change when omissions stay fixed.',
     [('Separating window length from the recorded choices',
       'Changing the activity window from 50 ms to the native 20 or 195 ms increased the score by 0.060 and 0.008. Moving from native shares to choice frequencies added 0.238 [0.213, 0.262] and 0.069 [0.037, 0.100]. Each comparison preserves the same observed timeout mass.'),
      ('Where the two tasks differ',
       'The softmax allocation at the last contributing bin raised the three-choice score by 0.277 relative to count shares and lowered the four-choice score by 0.211. These intermediate vectors have no fitted probability calibration. All were sampled at the recorded crossing on resolved paths.')]),
    ('timing',164,'What limits the change in departure time?',
     'People slowed by 171.9 and 168.7 ms from 68% to 92% replacement. Wang slowed by 46.2 and 122.2 ms. In three choices the first eligible departure was already 662.84 ms, later than the human mean at low replacement.',
     'Horizontal axes show replacement percentage. A and B use the fitted departure offsets. C and D average absolute cell differences. E and F compare separate pooled estimates with equal image weights within each category, first on shared images and then on those with ten decisions.',
     [('Which part of the delay increased?',
       'In three choices the entire slowdown came from waiting for a large enough gap. The minimum departure explains 20.63 ms of the 48.20 ms mean absolute difference. In four choices waiting for the rate threshold added 119.18 ms to the slowdown. The remaining 2.98 ms came from the gap and retries.'),
      ('Missing decisions affect the comparison',
       'At 92% with four choices the mean difference was −9.14 ms when pooled, +37.62 ms across 135 shared images and −26.49 ms across 90 images with all ten decisions. Selecting fully resolved images changes the stimulus set. Unresolved paths have no departure time.')]),
    ('confidence',164,'What accompanies high confidence on errors?',
     'Differences in scores on errors contributed +4.03 and +2.88 points to overall Wang minus human confidence gaps of +4.00 and +1.41. In four choices, lower scores on correct responses offset part of the difference.',
     'A–D show C1 results by replacement percentage. A and B use pointwise 95% intervals resampling people and model repeats. E and F show input favoring the rival at decision, new input favoring the target by +100 ms, target-leading activity then, and the human target response rate for those images.',
     [('The four-choice result depends on category',
       'Input favored the chosen rival on all 355 and 234 wrong decisions scoring at least 80. At +100 ms the target led in 15 and 197. In four choices, cup contributed 158 of those 197 and all 158 cup cases had a target lead by then. Other categories contributed 39 out of 76.'),
      ('Scope of the evidence',
       'Confidence uses a fitted map and only eligible paths. The cutoff is exploratory. These observations connect sensory input and subsequent population dynamics to errors on the fitted R10 sample. A causal test would need a controlled change in input, recurrence or the decision rule.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Error origins across 35 conditions | R10')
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
        line(12, 'ERROR ANALYSIS     /     R10', 9, TEAL, True)
        line(12, f'A41       /       {i:02d}   OF   08', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Error origins', 8, SUB)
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
        report.set_metadata(dict(title='Error origins across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Conv3 evidence, Wang activity and behavior'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
