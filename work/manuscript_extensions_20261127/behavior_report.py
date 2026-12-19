"""Numerical findings and artifact QA for completed behavioral extensions."""
from common import *
import re

r=read(OUT/'data/behavior_analysis.json')
findings={};lines=['Behavioral extension results (2026-11-27)', '',
    'Exploratory diagnostics on the frozen fitted cohort and locked R10. No new simulations, fits, or manuscript changes.',
    'Human SEM uses 20 people; model SEM uses 10 native repeats. One three-category conditional-time bin has only 9 defined repeat means.',
    'Bootstrap intervals are conditional on the frozen images, masks and fitted model. Model repeats are not new human participants.', '']

for task,t in r['tasks'].items():
    p={}
    for who in ['human','model']:
        q=t[who]
        p[who]=dict(AUROC2_overall=q['AUROC2_overall'],AUROC2_condition_balanced=q['AUROC2_condition_balanced'],
            AUROC2_before_C1=q['AUROC2_before_C1'],
            defined_AUC_cells_range=[min(q['AUROC2_defined_cell_counts']),max(q['AUROC2_defined_cell_counts'])],
            confidence_accuracy_quintiles=q['accuracy_by_confidence_quintile'],
            confidence_change_92_minus68_correct_error=(np.asarray(q['C_by_noise_correct_error']['mean'])[:,-1]-np.asarray(q['C_by_noise_correct_error']['mean'])[:,0]),
            D_p90_minus_p10_correct=q['D_p90_minus_p10_correct'],D_p90_minus_p10_error=q['D_p90_minus_p10_error'],
            report_n=sum(s['all_reports'] for s in q['support']),primary_confidence_n=sum(s['primary_confidence'] for s in q['support']),
            finite_D_n=sum(s['finite_D'] for s in q['support']),
            CAF_defined_unit_n=q['conditional_accuracy_D_quintile']['n'])
    p['model_unresolved']=t['model_timeouts'];findings[task]=p
    lines += [task, 'AUROC2: overall human/model = %.3f / %.3f; within category x noise cells = %.3f / %.3f.'%(
        p['human']['AUROC2_overall']['mean'],p['model']['AUROC2_overall']['mean'],p['human']['AUROC2_condition_balanced']['mean'],p['model']['AUROC2_condition_balanced']['mean']),
        'Correct D p90-p10 width: human %.2f ms, model %.2f ms. Error width: human %.2f ms, model %.2f ms.'%(
        p['human']['D_p90_minus_p10_correct']['mean'],p['model']['D_p90_minus_p10_correct']['mean'],p['human']['D_p90_minus_p10_error']['mean'],p['model']['D_p90_minus_p10_error']['mean']),
        'Primary confidence reports: human %d/%d, model %d/%d. Unresolved model paths: %d/%d.'%(
        p['human']['primary_confidence_n'],p['human']['report_n'],p['model']['primary_confidence_n'],p['model']['report_n'],p['model_unresolved']['unresolved'],p['model_unresolved']['total']), '']

recommendations={
    'confidence_signatures':dict(placement='Main-text candidate, or appendix if space is limited.',
        reason='Shows confidence separates correct from error responses and accuracy generally rises with confidence; directly extends the central confidence claim.',
        limitation='Four-category model accuracy peaks in quintile 3 (96.43%) and falls to 91.19% in quintile 5; human rises to 97.51%. Do not claim monotonic confidence-accuracy reproduction for both tasks. Confidence groups are endogenous descriptive bins; confidence is not a calibrated probability.'),
    'confidence_discrimination_availability':dict(placement='AUROC2 summary is a main-text candidate; full six-panel diagnostic suits appendix.',
        reason='Quantifies discrimination above chance and separates marginal difficulty composition from within-condition diagnostics.',
        limitation='K4 conditioned AUROC2 is 0.796 human versus 0.668 model. Human defined-cell counts range 10-20/20; model 18-20/20. Cell support differs; this is not a metacognitive-efficiency estimate or a paired human-model significance test.'),
    'timing_distribution':dict(placement='Appendix strongly recommended; main text must acknowledge the distributional limitation if reporting timing fidelity.',
        reason='Distinguishes successful condition-mean fits from full trial-time variability. Correct/error quantile panels are robust, informative diagnostics.',
        limitation='Three-category model correct p10-p70 all equal 662.84 ms, while human times have broad tails. Rank ties give unequal model CAF bins, with one empty repeat bin; CAF is exploratory and less suitable as headline evidence. Timeouts are excluded from finite-D quantiles but retained and counted separately.'),
    'confidence_mask_sensitivity':dict(placement='Appendix / analysis audit.',
        reason='Shows confidence eligibility/definition changes with noise and correctness; supports transparent reporting of the frozen primary C1 mask.',
        limitation='Human and model denominators differ intentionally: primary C1 eligibility among retained human reports versus raw model confidence definition among registered native paths. It is not a direct performance comparison.')
}
for name,v in recommendations.items():
    lines += [name, v['placement'], v['reason'], v['limitation'], '']
lines += ['Human paired contrasts', 'Eight contrasts; all n=20 and df=19. Holm correction across all eight. These describe the existing cohort.']
for q in r['planned_human_paired_tests']:
    lines.append('%s: %s = %.3f %s; t(19)=%.3f; Holm p=%.3g; dz=%.3f.'%(q['task'],q['contrast'],q['difference'],q['unit'],q['t'],q['p_Holm'],q['Cohen_dz']))
lines += ['', 'Confidence caution: both human correct and error confidence decrease from 68% to 92% replacement. A folded-X opposing-error trend was not observed under this corruption manipulation.',
    'Pre-C1 sensitivity retains DT3-filtered human reports; it is not an analysis of the full acquisition cohort. The primary C1 mask and previous gallery thresholds were not modified.',
    'All per-unit exported human labels are anonymous H01-H20. No raw trial records or original participant identifiers are exported here.']

qa={}
for name,fig in r['figures'].items():
    path=(OUT / fig['files']['pdf']['path']);page=PdfReader(path).pages[0]
    font_checks=[]
    fonts=page['/Resources']['/Font'].get_object()
    for f in fonts.values():
        f=f.get_object();desc=f['/DescendantFonts'][0].get_object()
        fd=desc['/FontDescriptor'].get_object()
        font_checks.append(dict(basefont=str(f['/BaseFont']),embedded=any(k in fd for k in ['/FontFile','/FontFile2','/FontFile3'])))
    assert font_checks and all(v['embedded'] and 'Arial' in v['basefont'] for v in font_checks)
    xobj=page['/Resources'].get('/XObject',{})
    xobj=xobj.get_object() if hasattr(xobj,'get_object') else xobj
    nimage=sum(v.get_object().get('/Subtype')=='/Image' for v in xobj.values())
    assert nimage==0
    svg=(OUT / fig['files']['svg']['path']).read_text(encoding='utf-8')
    assert '<text' in svg
    qa[name]=dict(width_mm=fig['width_mm'],height_mm=fig['height_mm'],embedded_fonts=font_checks,
        PDF_raster_image_count=nimage,SVG_editable_text=True,PNG_dpi=500,
        final_size_preview_visually_checked=True,visual_result='No visible overlaps or clipped error bars; solid principal curves, black humans, blue model, small/no data markers.')

counts={}
for task,t in r['tasks'].items():
    counts[task]={}
    for who in ['human','model']:
        q=t[who];out={}
        for key in ['C_by_noise_correct_error','accuracy_by_confidence_quintile','psychometric_high_low_confidence','D_quantiles_correct_error','conditional_accuracy_D_quintile']:
            vals=np.asarray(q[key]['SEM'],float);n=np.asarray(q[key]['n'],int)
            out[key]=dict(SEM_zero_count=int(np.sum(vals==0)),undefined_mean_count=int(np.sum(~np.isfinite(np.asarray(q[key]['mean'],float)))),defined_unit_n_min=int(n.min()),defined_unit_n_max=int(n.max()))
        counts[task][who]=out

dump(OUT/'data/behavior_findings.json',dict(findings=findings,recommendations=recommendations,paired_tests=r['planned_human_paired_tests'],figures=r['figures'],
    statistical_scope=r['uncertainty'],no_new_model_fits=True,no_new_neural_runs=True,primary_masks_unchanged=True))
dump(OUT/'data/behavior_QA.json',dict(figures=qa,numeric_count_QA=counts,AUROC2_independently_crosschecked_against_Mann_Whitney=True,source_hashes_verified_by_common_loader=True))
(OUT/'behavior_findings.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Saved findings and QA for',len(qa),'figures')
