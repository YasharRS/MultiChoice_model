"""Plot actual locked R10 endpoints against frozen human targets; no fitting."""
from pathlib import Path
from hashlib import file_digest
from datetime import datetime, timezone
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
DATA=ROOT/'output/unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted'
OUT=ROOT/'output/unit_wang_4class_R10_20261122_01/figures'
PDF_DIR=ROOT/'output/pdf/unit_wang_4class_R10_20261122_01'
WIDTH_MM=173.8;HEIGHT_MM=160.
LEVELS=np.array([68,74,80,86,92])
HUMAN='#263f4c';MODEL='#00827f'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def pin(path):
    path=Path(path).resolve()
    with path.open('rb') as stream:digest=file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest,bytes=path.stat().st_size)


def main():
    report_path=DATA/'r10_4class/pooled/report.json';report=read(report_path)
    summary=read(DATA/'r10_4class/pooled/summary.json')
    arrays_path=report_path.parent/report['arrays_file']
    assert pin(arrays_path)['sha256']==report['arrays_sha256']
    assert report['task']=='4class' and report['images']==720 and report['actual_repeats']==10
    assert report['native_trials']==7200 and report['actual_repeat_ids']==list(range(10))
    assert report['readout']==dict(family='causal_same_winner',window_ms=195.,threshold_hz=5.,gap_hz=.25,dwell_ms=12.)
    assert report['frozen_confidence_window_ms']==50 and report['fixed_DT_offset_s']==.40484409904298024
    assert report['confidence_mapping_refitted'] is False and report['readout_refitted'] is False
    with np.load(arrays_path,allow_pickle=False) as archive:a={key:archive[key] for key in archive.files}
    reference_path=DATA/'payload/reference/aggregate_reference.npz'
    assert pin(reference_path)['sha256']==report['identity']['reference']['aggregate_reference.npz']
    with np.load(reference_path,allow_pickle=False) as archive:
        ref={key[len('4class__'):]:archive[key] for key in archive.files if key.startswith('4class__')}
    np.testing.assert_array_equal(a['classes'],ref['classes'])
    np.testing.assert_array_equal(np.unique(a['repeat_ids']),np.arange(10))
    assert len(a['choice'])==7200 and a['C1_mask'].sum()==5580
    for repeat in range(10):
        np.testing.assert_array_equal(np.sort(a['image_indices_0'][a['repeat_ids']==repeat]),np.arange(720))
    assert a['per_repeat_cell_endpoints'].shape==(10,3,20)
    sem=np.std(a['per_repeat_cell_endpoints'],axis=0,ddof=1)/np.sqrt(10)
    np.testing.assert_allclose(sem,a['neural_repeat_SEM'],rtol=0,atol=1e-12)

    font_records=[]
    for filename in ('arial.ttf','arialbd.ttf'):
        candidates=[Path('C:/Windows/Fonts')/filename,
            ROOT/'work/unit_local_joint_refit_20261121_01/reference/fonts'/filename]
        path=next((p for p in candidates if p.is_file()),None)
        if path is None:raise FileNotFoundError('Actual Arial font required: '+filename)
        font_manager.fontManager.addfont(str(path))
        assert font_manager.FontProperties(fname=path).get_name()=='Arial'
        font_records.append(pin(path))
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.6,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
    OUT.mkdir(parents=True,exist_ok=True);PDF_DIR.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(3,4,figsize=(WIDTH_MM/25.4,HEIGHT_MM/25.4),squeeze=False)
    fig.subplots_adjust(left=.112,right=.986,bottom=.13,top=.87,wspace=.27,hspace=.32)
    handles=[Line2D([],[],color=HUMAN,marker='o',markersize=3,linewidth=1,label='Human'),
        Line2D([],[],color=MODEL,marker='^',markersize=3.1,linewidth=1,label='Wang R10')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=2,frameon=False,fontsize=8)
    fig.supxlabel('Noise (%)',y=.065,fontsize=9)
    fig.text(.112,.027,'720 images x 10 fresh repeats; prelocked readout; no refit.',fontsize=7)
    fig.text(.112,.009,'Human choice/DT:95% CI; confidence:SEM. Wang bars:actual-repeat SEM.',fontsize=7)
    model_arrays=[a['cell_accuracy_percent'],a['cell_DT_s'],a['cell_confidence']]
    human_arrays=[ref['human_accuracy']*100,ref['human_DT_s'],ref['human_confidence']]
    dt_upper=max(1.,float(np.ceil((max(float(np.max(a['cell_DT_s']+sem[1])),float(np.max(ref['human_DT_band'])))+.025)/.2)*.2))
    rows=[]
    for c,class_name in enumerate(a['classes']):
        ix=slice(c*5,c*5+5)
        for row in range(3):
            ax=axes[row,c];human=human_arrays[row][ix];model=model_arrays[row][ix]
            if row<2:
                band=ref['human_accuracy_band' if row==0 else 'human_DT_band'][:,ix]
                ax.fill_between(LEVELS,band[0],band[1],color=HUMAN,alpha=.11,linewidth=0)
                ax.plot(LEVELS,human,color=HUMAN,marker='o',markersize=3,linewidth=1)
            else:
                ax.errorbar(LEVELS,human,yerr=ref['human_confidence_SEM'][ix],color=HUMAN,marker='o',
                    markersize=3,linewidth=1,elinewidth=.6,capsize=1.6,capthick=.6)
            ax.errorbar(LEVELS,model,yerr=sem[row,ix],color=MODEL,marker='^',markersize=3.1,
                linewidth=1,elinewidth=.6,capsize=1.6,capthick=.6)
            ax.set_xlim(65,95);ax.set_xticks(LEVELS);ax.tick_params(axis='x',labelbottom=row==2)
            if row==0:
                ax.set_ylim(0,104);ax.set_yticks([0,25,50,75,100]);ax.set_title(str(class_name).capitalize(),fontsize=9,pad=8)
            elif row==1:
                ax.set_ylim(0,dt_upper);ax.set_yticks(np.arange(0,dt_upper+.001,.2))
            else:
                ax.set_ylim(0,104);ax.set_yticks([0,25,50,75,100])
            if c==0:ax.set_ylabel(['Correct choices (%)','Aligned DT (s)','Confidence (0-100)'][row],labelpad=6)
            else:ax.tick_params(axis='y',labelleft=False)
            ax.tick_params(axis='both',length=3,width=.6,pad=3)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['bottom','left']].set_color('#9eb1bd')
            ax.grid(axis='y',color='#e1e9ee',linewidth=.45);ax.set_axisbelow(True)
            ax.text(-.03,1.05,chr(65+row*4+c),transform=ax.transAxes,fontsize=10.5,fontweight='bold',va='bottom')
        for noise_index,noise in enumerate(LEVELS):
            j=c*5+noise_index
            rows.append(dict(class_name=str(class_name),noise_percent=int(noise),
                human_choice_percent=float(human_arrays[0][j]),Wang_R10_choice_percent=float(model_arrays[0][j]),
                human_choice_95CI_lower_percent=float(ref['human_accuracy_band'][0,j]),human_choice_95CI_upper_percent=float(ref['human_accuracy_band'][1,j]),
                Wang_choice_actual_repeat_SEM_pp=float(sem[0,j]),
                human_DT_s=float(human_arrays[1][j]),Wang_R10_DT_s=float(model_arrays[1][j]),
                human_DT_95CI_lower_s=float(ref['human_DT_band'][0,j]),human_DT_95CI_upper_s=float(ref['human_DT_band'][1,j]),
                Wang_DT_actual_repeat_SEM_s=float(sem[1,j]),
                human_confidence_points=float(human_arrays[2][j]),Wang_R10_confidence_points=float(model_arrays[2][j]),
                human_confidence_SEM_points=float(ref['human_confidence_SEM'][j]),Wang_confidence_actual_repeat_SEM_points=float(sem[2,j])))
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.get_window_extent()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box=text.get_window_extent(renderer)
            if box.x0<bounds.x0-1 or box.x1>bounds.x1+1 or box.y0<bounds.y0-1 or box.y1>bounds.y1+1:
                raise ValueError('Text outside final physical page: '+text.get_text())
    pdf=PDF_DIR/'choice_DT_confidence_R10_vs_human.pdf'
    svg=OUT/'choice_DT_confidence_R10_vs_human.svg'
    png=OUT/'choice_DT_confidence_R10_vs_human.png'
    preview=OUT/'choice_DT_confidence_R10_vs_human_preview.png'
    fig.savefig(pdf);fig.savefig(svg);fig.savefig(png,dpi=500);fig.savefig(preview,dpi=150);plt.close(fig)
    with (OUT/'plot_data.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
    manifest=dict(status='rendered_pending_visual_QA',created_at_utc=datetime.now(timezone.utc).isoformat(),
        figure_size_mm=[WIDTH_MM,HEIGHT_MM],class_order=a['classes'].tolist(),
        panel_rows=['Correct choices (%)','Aligned DT (s)','Confidence (0-100)'],
        actual_native_repeats=10,actual_unique_images=720,actual_native_trials=7200,
        scientific_source_report=pin(report_path),scientific_arrays=pin(arrays_path),frozen_human_reference=pin(reference_path),
        actual_repeat_SEM_recomputed_and_matched=True,font='Arial',font_files=font_records,
        typography_pt=dict(axis_title=9,tick=8,class_title=9,panel_letter=10.5,footer=7),main_curve_width_pt=1,
        human_uncertainty='Choice/DT frozen95% confidence bands; confidence frozen participant SEM.',
        model_uncertainty='SD across10 actual repeat cell endpoint means with ddof1, divided by sqrt10.',
        plotted_DT_unit='seconds including fixed empirical offset',DT_offset_s=report['fixed_DT_offset_s'],
        confidence_window_ms=50,confidence_mapping_refitted=False,readout_refitted=False,
        files=dict(PDF=pin(pdf),editable_SVG=pin(svg),PNG_500dpi=pin(png),preview_150dpi=pin(preview),plot_data=pin(OUT/'plot_data.csv')),
        code=pin(Path(__file__)),new_native_runs=0,new_readout_fits=0,remote_actions=0)
    (OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=manifest['status'],PDF=str(pdf),preview=str(preview),size_mm=[WIDTH_MM,HEIGHT_MM],class_order=a['classes'].tolist())))


if __name__=='__main__':main()
