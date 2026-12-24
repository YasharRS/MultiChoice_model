"""Illustrated A42 report. Place each embedded-font figure at its native size."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'05_neural'))
from A38_transfer.report import (BytesIO, pdf, findfont, FontProperties, HexColor, A4,
                                 mm, simpleSplit, pdfmetrics, TTFont, Canvas, INK, SUB,
                                 TEAL, WIDTH, LEFT)

PAGES = [
    ('repeat_range',164,'How much depends on the ten recorded repeats?',
     'All 1,023 nonempty subsets per task kept mean absolute errors in accuracy and departure time below the original numerical references. Agreement was less consistent for individual conditions, especially when few paths resolved.',
     'Each line averages the condition mean absolute error (MAE) across all subsets of a given size. Shading spans their minimum to maximum. Accuracy is in percentage points (pp). The human estimates and images remain fixed. The panels use different vertical scales.',
     [('Separating the two halves',
       'Across 126 splits into disjoint halves, accuracy estimates differed by 1.05 and 0.98 points on average across conditions. Mean departure times differed by 1.57 and 3.29 ms. With nine repeats, 104 of 105 signed differences from human performance kept their direction under every omission.'),
      ('Why retain the tenth repeat?',
       'In three choices, repeat ten had 395 defined confidence scores among 418 eligible paths (94.50%). Removing it increased the accuracy MAE by 0.09 points. We retain it along with its coverage failure. Subsets overlap and do not represent independent replications.')]),
    ('sampling',164,'Which sample changes the fit most?',
     'Resampling participants and repeats kept both primary errors inside their references in 91.82% and 97.38% of draws. Including object resampling reduced those fractions to 34.24% and 50.90%. Accuracy drove most of the change.',
     'Circles mark medians and bars span the 2.5th to 97.5th percentiles across 5,000 draws. Runs are repeats. P + R combines people and repeats. All adds objects. Dotted lines mark observed errors divided by fixed references. The dashed line marks 1. Confidence is secondary.',
     [('Repeats are only one source of uncertainty',
       'Across all 35 conditions the largest isolated spread in the accuracy difference came from objects. For departure time it came from people in every condition. Confidence depended more on people in 24 conditions and more on objects in 11.'),
      ('Interpreting the frequencies',
       'Sampling whole objects preserves their views and replacement levels. With all three sources varying, the median accuracy errors were 8.95 and 6.09 points. These frequencies describe sensitivity within the fitted data. They cannot predict the chance of meeting a criterion on unseen objects.')]),
    ('sign_map',164,'Where does the direction of a difference persist?',
     'The sign of a model minus human difference depends on which sources of variation we include. Only seven of 105 pointwise intervals excluded zero when people, objects and recorded repeats all varied.',
     'Each number is the percentage of valid draws retaining the original direction in that cell. Rows denote targets. Columns denote foreground replacement in percent. Near 50% the direction is uncertain. All cells have 5,000 draws except four-choice cow confidence at 92%, with 4,998.',
     [('Examples across the grid',
       'Three-choice cow at 80% was the only accuracy interval excluding zero, +18.75 points [2.64, 34.86]. The three four-choice departure intervals excluding zero were for car at 68%, 74% and 80%. With three choices, the confidence intervals for cow, dog and horse at 92% lay above zero.'),
      ('Endpoints across categories',
       'The three-choice model slowed 125.64 ms less than people from 68% to 92% [44.78, 217.02]. The four-choice shortfall was 46.52 ms [−18.30, 118.20]. The intervals are exploratory and do not adjust for scanning multiple conditions.')]),
    ('visual',164,'Which changes alter the incoming evidence?',
     'Removing any one selected Conv3 site left the integrated leader aligned with at least 94.97% and 98.08% of recorded choices. Delaying delivery by 16.7 ms reduced alignment to 65.92% and 95.48% at the original stopping times.',
     'A and B show the largest absolute shift in agreement after deleting one site, in percentage points. C–F show agreement among resolved paths with a change in allocation sharpness or delivery timing. Orange squares indicate the unperturbed schedule. Vertical scales differ.',
     [('The worst site can differ across images',
       'Of 141 and 770 distinct sites, no single deletion changed more than 3.86% and 0.86% of input leader states. Allowing a different site to matter for each path raised the affected fractions to 11.67% and 2.78%. A positive common gain preserved leader identity by construction.'),
      ('What the timing test measures',
       'We shifted the schedule while holding the spike trains, decision times and choices fixed. This changes how much evidence is available at observation. Estimating a behavioral response to delayed input or different gain would require new circuit simulations.')]),
    ('readout',164,'Which decision rules change recorded outcomes?',
     'Opening the gate 5 ms earlier switched 128 of 5,400 three-choice outcomes. Lowering the four-choice rate threshold by 10% changed 129 of 7,200 outcomes, comprising 70 switches and 59 new decisions.',
     'W, R and G vary window, rate and gap by ±10%. T changes gate time by 5 ms and D changes dwell by 1 ms in the indicated direction. The axes show the nine local decision changes per task. Two confidence-only window changes leave choices and times fixed.',
     [('Why identical percentage changes differ',
       'The original three-choice rate threshold requires one spike. Both local changes still require one spike, leaving all decisions fixed. The four-choice rate criterion changed from 469 spikes to 422 or 515. Its two neighboring gap settings changed only two and zero outcomes.'),
      ('Small average errors can coexist with control failures',
       'All 37 changes per task kept both primary point errors below their numerical references. Lowering the three-choice gap by 10% left only seven repeats passing response controls. Lowering the four-choice rate by 10% left eight. Background responses accounted for these failures.')]),
    ('local_map',164,'Where do small changes matter most?',
     'Three-choice cow at 74% showed the largest local accuracy change, 6.67 points. Four-choice cup at 92% showed the largest local time change, 18.49 ms. Different conditions can be sensitive for different reasons.',
     'Each entry shows the largest absolute change in a model estimate across 11 single changes relative to the original setting. These include changes of ±10% to the 50 ms confidence window. Each row of panels shares one color scale. The horizontal axis shows replacement percentage.',
     [('Signs across analyses',
       'The direction of the human comparison persisted in 91 of 105 cells across all 11 local changes and in 92 of 105 across all five-repeat subsets. Eighty-three comparisons retained their direction in both analyses. We varied the reader and the repeat set separately.'),
      ('Combined changes',
       'Changing window, rate and gap together at eight combinations of ±10% changed 53–127 outcomes with three choices and 56–200 with four. Up to 58 and 73 paths changed only under a combined perturbation, showing why adding single effects can miss a response.')]),
    ('selection',164,'Why can a stricter rule lower the mean time?',
     'At 92% replacement, raising the four-choice rate threshold by 10% delayed the cup responses observed under both rules by 5.57 ms. Losing ten responses lowered the mean by 24.06 ms. The net departure time fell by 18.49 ms.',
     'A and B compare a 10% increase in the gap or rate threshold with the original rule. The effects of shared and lost paths sum to the total shift. C–F change only the deadline. Orange squares mark the original deadline. Times on the horizontal axes are rounded for display.',
     [('Why the sample matters',
       'On the same paths, stricter thresholds could only maintain or delay the first qualifying choice. The change in which paths still resolved reversed the sign for four-choice cow and cup at 92%. Timeouts always count against accuracy and never receive an invented departure time.'),
      ('Changing the observation horizon',
       'Giving the three-choice reader 100 ms more recovered two of 147 timeouts. Ending the four-choice observation at 566.7 ms removed 49 responses. The 92% minus 68% slowing remained smaller than in people for all tested deadlines. The comparison uses only available recorded spikes.')]),
    ('mappings',164,'How much depends on the reporting scale?',
     'Changing the confidence slope by ±20% moved the number of errors scoring at least 80 from 208 to 485 with three choices and from 82 to 313 with four. The ordering of confidence scores remained unchanged.',
     'Each comparison keeps decisions and valid paths fixed. A and B add a constant to the fitted departure offset. C–F multiply the coefficient of the log-transformed positive gap in the confidence map. Orange squares indicate the original values. Confidence uses C1 eligibility.',
     [('A fixed time shift',
       'A constant offset changes the mean departure gap one for one. It cancels when comparing 92% with 68% replacement, so it cannot fix the deficit in slowing. A change in the reader can affect both the waiting time and the set of resolved paths.'),
      ('A fixed score threshold',
       'The original numbers of high-confidence errors were 355 and 234. A positive monotone map preserves the pooled ranking of correct and incorrect responses, giving AUROC2 values of 0.638 and 0.679 throughout the slope and intercept checks. Counts above a fixed score depend on the map.')]),
    ('histories',164,'Does the account of wrong decisions survive?',
     'At the original decision, the chosen rival led in counts, integrated input and 50 ms activity on 85.7% and 46.0% of wrong choices. That ordering held across the tested readers and single-site deletions. A timing shift could reverse it.',
     'A varies the gate relative to its original value in ms. B varies dwell duration in ms. C and D shift only delivery at the recorded stopping time. E and F show ranges of three-way agreement across individual checks. The dashed line marks R10. Each percentage uses the relevant wrong paths.',
     [('Two different comparisons',
       'Reader changes can alter the chosen option, decision time and set of errors. Delaying the input alone holds all three fixed. At a 16.7 ms delay, agreement fell to 56.5% in three choices and rose to 73.1% in four. This describes a timing dependency in the measured alignment.'),
      ('Scope of the result',
       'The archive supports repeat comparisons, resampling and alternative readings of fixed activity. Recurrence, synaptic conductances, membrane constants and sensory noise were held fixed. The original formal task decisions remain unchanged. No independent generalization test was performed.')]),
    ('layers',164,'Do early visual associations survive adjustment?',
     'Early Conv3 activity correlated with human accuracy at 0.70 and 0.87 across conditions. Removing average category and replacement effects changed the correlations to −0.51 and +0.67. The three-choice sign then depended on which conditions remained.',
     'Early activity is the percentage of sites active by bin five. Points use all 15 or 20 conditions. Bars span estimates after omitting one target category or one replacement level in turn. Both variables are centered again within every reduced grid. The bars describe observed ranges.',
     [('A common trend can dominate',
       'Increasing replacement tends to reduce both early activity and accuracy. Under adjustment, the Conv3 correlations with human accuracy ranged from −0.91 to +0.24 in three choices and +0.14 to +0.88 in four. In both tasks dropping cow changed the adjusted estimate most.'),
      ('How much evidence remains?',
       'Among the 128 original Conv1 and Conv2 comparisons, 91 raw Pearson signs and 48 adjusted Pearson signs survived every omission. The adjusted statistics use a small set of interactions. The patterns are exploratory and do not establish that these sites drive human behavior.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Stability and sensitivity across 35 conditions | R10')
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
        line(12, 'STABILITY     /     R10', 9, TEAL, True)
        line(12, f'A42       /       {i:02d}   OF   10', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Stability and sensitivity', 8, SUB)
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
        report.set_metadata(dict(title='Stability and sensitivity across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Sampling, inputs, decision criteria and behavior'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
