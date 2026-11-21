"""Move four-class annotations away from the old unweighted baseline curve."""
from run_unit_selection import HERE,ROOT,OUT,read,write,pin
import build_unit_figures as figs
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import shutil

snapshot=OUT/'interim_comparison_01';report=read(snapshot/'report.json')
manifest=read(snapshot/'figure_manifest.json');pdf=ROOT/'output/pdf'/HERE.name/'interim_unit_vs_weighted_01.pdf'
figs.setup();figs.OUT=snapshot
with PdfPages(pdf) as book:
    for task in ('3class','4class'):
        figure,height=figs.figure(task,report);name='unit_psychometric_'+task
        figure.savefig(snapshot/(name+'.svg'));figure.savefig(snapshot/(name+'.png'),dpi=500);book.savefig(figure);plt.close(figure)
shutil.copy2(pdf,snapshot/'interim_unit_vs_weighted.pdf')
manifest.update(pdf=pin(pdf),figure_code=pin(HERE/'build_unit_figures.py'),revision_code=pin(__file__),
    revision='Moved four-class annotations to clear the dotted comparison curve. All scientific values and dimensions unchanged.',
    preserved_draft='draft_before_annotation_fix',visual_inspection='pending')
write(snapshot/'figure_manifest.json',manifest)
