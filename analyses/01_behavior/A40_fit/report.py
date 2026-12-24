"""Assemble the reviewed A40 report for the frozen R10 data only."""
import argparse
from pathlib import Path
from io import BytesIO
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
    ('profiles',164,'How closely did Wang follow human behavior?',
     'Accuracy fell as images degraded in both tasks. In the three-choice task the average departure times were nearly identical, yet people slowed by 172 ms across the endpoints while Wang slowed by only 46 ms.',
     'Each point averages categories at a fixed percentage of foreground pixels replaced. Bars show one standard error across 20 participant means or 10 native repeat means. Accuracy counts unresolved paths as incorrect. Time uses decisions only. Confidence uses the C1 screen.',
     [('What the task averages capture',
       'We compared 25,109 screened human trials and 12,600 frozen Wang paths for the same image sets. The mean absolute errors across conditions were 5.12 and 3.61 percentage points for accuracy, 48.20 and 33.17 ms for cursor departure, and 7.15 and 4.29 points for confidence.'),
      ('What changes at higher replacement',
       'With three choices, confidence fell by 32.37 points in humans and 14.06 in Wang. With four choices those declines were 19.12 and 17.44 points. Four-choice accuracy fell 5.76 percentage points more in Wang. All comparisons describe the fitted sample.')]),
    ('residuals',164,'Which of the 35 conditions drove the errors?',
     'At 80% replacement in the three-choice task, Wang was 18.75 percentage points more accurate than humans for cow. The corresponding gaps for dog and horse were each below half a percentage point.',
     'Every cell is Wang minus human. Teal denotes a larger model value and rust a smaller value. Color scales are shared across the two tasks within each row. Departure values are in milliseconds, accuracy in percentage points and confidence in points on a 0–100 scale.',
     [('Timing differences can cancel',
       'At 80% with three choices, Wang departed 45.94 ms earlier for cow, 10.73 ms earlier for dog and 58.57 ms later for horse. The average gap was only +0.63 ms. The mean absolute gap across these categories was 38.41 ms.'),
      ('Two different patterns of confidence error',
       'With three choices, Wang exceeded human confidence for all three categories at 92% replacement. With four choices, model confidence was 9.39 points lower for car but 12.86 higher for cup at that level. Averaging across categories hides those opposing signs.')]),
    ('diagnostics',164,'How informative are the reference margins?',
     'The accuracy and departure errors fell below their respective human reference margins in both tasks. Resampling the objects as well as observers and repeats increased the upper accuracy estimates beyond both margins.',
     'A and B compare point estimates and 95th percentiles of bootstrap mean absolute error (MAE) with each reference margin. The dashed line marks a ratio of one. C and D compare three predictors. E and F partition squared error across the balanced condition grid. Confidence is secondary.',
     [('What remains uncertain',
       'For fixed images the three-choice accuracy upper estimate was 8.54 points against a margin of 8.14. With four choices it was 5.65 against 6.14. Resampling objects raised these estimates to 12.80 and 8.59. These are sensitivity checks on the same fit.'),
      ('What a simple reference can reproduce',
       'Predicting each condition from human means for the other categories at the same replacement level met all six numerical references. This benchmark uses human data. In three choices, 67.6% of squared timing error varied with replacement alone. With four, 60.6% varied with category alone.')]),
    ('choices',164,'When does response coverage change the result?',
     'At 92% replacement with four choices, 211 of 1,440 paths timed out. The accuracy gap was −3.77 percentage points with all paths and +7.47 points when we retained only paths with a recorded choice.',
     'A and B compare two denominators with the same human reference. C and D show the fraction of paths with no decision. E and F compare mean absolute accuracy error with total variation over all named choices plus an unresolved outcome. Both distances use equal category weights.',
     [('Why both estimates matter',
       'The registered outcome counts timeouts as incorrect. Restricting to resolved paths changes the sampled images. Nine four-choice images at 92% elicited no decision in any repeat. Restricting to shared images and averaging each image equally within its category gave a +5.54 point gap.'),
      ('Which alternatives attracted errors?',
       'For four-choice cow at 92%, Wang was 3.69 points less accurate, but the full response distributions were 30.28 points apart. Of 360 paths, 109 timed out. The registered accuracy difference alone gives limited information about how often the circuit selected each rival.')]),
    ('timing',164,'How much did departure times vary?',
     'Wang reproduced far less of the variation in departure times than the mean errors suggest. The middle 80% of correct three-choice departures spanned 643 ms in people and just 14 ms in Wang.',
     'A and B average percentiles across participants or repeats. C and D show P90 minus P10 with pointwise 95% bootstrap intervals. E and F compare accuracy in the slowest and fastest fifths within conditions. E uses expected ordering of ties and F uses intact ties. Negative gaps indicate lower accuracy on slow responses.',
     [('An early limit with three choices',
       'The gate and fitted offset impose a minimum departure of 662.84 ms. Seven of 15 human means were below that limit. Of 5,253 recorded decisions, 3,704 were at the minimum. Keeping exact ties together left both extreme fifths populated in only nine of 150 repeat–condition combinations.'),
      ('The four-choice comparison',
       'The slowest responses were 14.11 points less accurate than the fastest for humans at 68% replacement and 27.32 points less accurate at 92%. The corresponding Wang differences were zero and −11.00 points. The size of the gap depended on the category.')]),
    ('confidence',164,'What did confidence reveal about errors?',
     'With four choices, average confidence on correct responses was 82.28 in humans and 81.72 in Wang. On errors it was 51.94 in humans and 70.01 in Wang. This difference helps explain weaker separation of correct choices from errors.',
     'A and B show means by outcome. C and D show how often a correct response outranked an error in confidence, giving half credit for ties. Bars indicate pointwise 95% intervals. E and F divide eligible reports by screened human trials or all model paths at each level.',
     [('Comparisons within conditions',
       'Within four-choice conditions, mean AUROC2 was 0.796 for humans and 0.668 for Wang. The difference was −0.128 [−0.171, −0.076]. With three choices the values were 0.629 and 0.621. Only units with both outcomes contributed to each contrast.'),
      ('Coverage limits',
       'The C1 screen retained 418 and 558 images before requiring a defined model confidence. The tenth three-choice repeat supplied 395 of 418 possible reports, below the 95% criterion. All ten repeats remain in the analysis. Confidence discrimination does not establish probability calibration.')]),
    ('images',164,'Did the same images cause difficulty?',
     'The rank correlation of human and Wang accuracy across conditions was 0.752 with three choices and 0.916 with four. For differences among images within conditions, the correlations were −0.004 and 0.265.',
     'A and B compare raw image ranks with ranks after centering each source within category and replacement. Intervals resample objects within category. C and D use the largest named choice share. E and F compare choice probabilities using equal image weights. Lower Brier scores are better.',
     [('Choice concentration',
       'The average share of the most frequent named choice was 94.61% for Wang and 60.83% for people with three choices. With four it was 94.92% and 84.66%. Repeats of an image often gave the same response even when people disagreed.'),
      ('A probability check',
       'The Wang Brier score was 1.062 against 0.667 for uniform choices in the three-choice task. With four choices it was 0.489 against 0.750. Other observers on the same image gave lower scores than Wang in every condition. Three-choice image assignments carry additional uncertainty.')]),
    ('participants',164,'How well did Wang describe individual observers?',
     'After removing each observer’s average confidence, the other 19 observers described the shape of the confidence profile more closely than Wang for 16 of 20 people in each task.',
     'A–D show the mean rank correlation with an individual across shared images. C and D first subtract category and replacement means. E and F count observers with lower mean absolute error for each predictor after centering the condition profiles by their respective overall means.',
     [('Confidence on the same images',
       'The mean within-condition correlation between Wang and an individual’s confidence was 0.018 and 0.124. The other observers averaged 0.252 and 0.324. Only the human reference excluded the observer being evaluated.'),
      ('Scope of the fit',
       'The model was selected using information from these observers and images. Group averages, ordering of individual images and agreement with one participant answer different questions. The comparisons do not establish performance on new people or identify a unique neural mechanism.')])
]


def make_text():
    for name, weight in [('Arial', 'normal'), ('ArialBold', 'bold')]:
        font = findfont(FontProperties(family='Arial', weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    stream = BytesIO()
    sheet = Canvas(stream, pagesize=A4, invariant=1, initialFontName='Arial')
    sheet.setTitle('Human and Wang fit across 35 conditions | R10')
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
        line(12, 'HUMAN AND WANG     /     R10', 9, TEAL, True)
        line(12, f'A40       /       {i:02d}   OF   08', 9, SUB, True, True)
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
        line(289, 'MultiChoice_model    /    Human and Wang fit', 8, SUB)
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
        report.set_metadata(dict(title='Human and Wang fit across 35 conditions | R10',
                                 author='MultiChoice_model', subject='Behavioral fit across 35 conditions'))
        output.parent.mkdir(exist_ok=True, parents=True)
        report.save(output, garbage=4, deflate=True, no_new_id=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
