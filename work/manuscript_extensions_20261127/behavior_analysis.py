"""Completed-R10 behavioral extensions; all analyses conditional on frozen fits.

No new neural simulation, parameter fit, reader search or manuscript mutation.
Unit-level summaries retain 20 people / 10 native repeats, never images as people.
"""
from common import *
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import rankdata, ttest_rel, mannwhitneyu

RNG=np.random.default_rng(2026112702)
QUANTILES=np.array([.1,.3,.5,.7,.9])
LIGHT={'human':'#929292','model':'#A7C7E1'}
COLOR={'human':HUMAN,'model':MODEL}
FIGURES={};RESULTS={};PAIRED=[]


def groupbin(values, n=5):
    """Rank quintiles, equal ranks stay together; no arbitrary tie splitting."""
    values=np.asarray(values,float)
    return np.minimum(n-1, np.floor(n*(rankdata(values,method='average')-.5)/len(values)).astype(int))


def auroc(correct,confidence):
    correct=np.asarray(correct,bool);confidence=np.asarray(confidence,float)
    keep=np.isfinite(confidence);correct=correct[keep];confidence=confidence[keep]
    nc,ne=correct.sum(),(~correct).sum()
    if nc==0 or ne==0:return np.nan
    ranks=rankdata(confidence,method='average')
    estimate=(ranks[correct].sum()-nc*(nc+1)/2)/(nc*ne)
    check=mannwhitneyu(confidence[correct],confidence[~correct],method='asymptotic').statistic/(nc*ne)
    np.testing.assert_allclose(estimate,check,rtol=0,atol=1e-12)
    return estimate


def roccurve(correct, confidence):
    """Empirical vertices in descending threshold order, grouping equal scores."""
    correct = np.asarray(correct, bool)
    scores = np.asarray(confidence, float)
    if scores.ndim != 1 or correct.shape != scores.shape:
        raise ValueError("Expected aligned one-dimensional outcomes and scores")
    keep = np.isfinite(scores)
    scores, correct = scores[keep], correct[keep]
    if not correct.any() or correct.all():
        return None
    order = np.argsort(-scores, kind="stable")
    y, v = correct[order], scores[order]
    ends = np.r_[v[:-1] != v[1:], True]
    fpr = np.r_[0., np.cumsum(~y)[ends] / (~y).sum()]
    tpr = np.r_[0., np.cumsum(y)[ends] / y.sum()]
    return fpr, tpr


def mean_roc(curves, unit_areas):
    """Equal-unit mean on the union of knots. Duplicate x preserves vertical jumps."""
    valid = [curve for curve in curves if curve is not None]
    if not valid:
        return np.array([0., 1.]), summary(np.full((len(curves), 2), np.nan))
    knots = np.unique(np.concatenate([x for x, _ in valid]))
    grid = np.repeat(knots, 2)
    values = np.full((len(curves), grid.size), np.nan)
    for i, curve in enumerate(curves):
        if curve is None:
            continue
        x, y = curve
        # For knots absent from this unit, join the preceding upper endpoint
        # to the following lower endpoint. Mixed-score ties stay diagonal.
        left = np.searchsorted(x, knots, side="left")
        right = np.searchsorted(x, knots, side="right") - 1
        hit = left <= right
        values[i, 0::2] = y[left]
        values[i, 1::2] = y[right]
        j, k = right[~hit], left[~hit]
        fraction = (knots[~hit] - x[j]) / (x[k] - x[j])
        values[i].reshape(-1, 2)[~hit] = (y[j] + fraction * (y[k] - y[j]))[:, None]
    areas = ((values[:, 1:] + values[:, :-1]) * np.diff(grid) / 2).sum(axis=1)
    np.testing.assert_allclose(areas, unit_areas, rtol=0, atol=1e-12, equal_nan=True)
    # A jump shared by no unit needs just one copy of its abscissa.
    jumps = np.any(values[:, 1::2] > values[:, 0::2], axis=0)
    keep = np.ones(grid.size, bool)
    keep[1::2] = jumps
    rec = summary(values[:, keep])
    x, y = grid[keep], rec["mean"]
    rec["area"] = float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))
    np.testing.assert_allclose(rec["area"], np.nanmean(unit_areas), rtol=0, atol=1e-12)
    return x, rec


def unit_bootstrap(values, B=4000):
    v=np.asarray(values,float);v=v[np.isfinite(v)]
    if not len(v):return dict(mean=None,CI95=[None,None],n=0)
    draws=v[RNG.integers(len(v),size=(B,len(v)))].mean(axis=1)
    return dict(mean=float(v.mean()),CI95=np.quantile(draws,[.025,.975]),n=len(v),
                SEM=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None)


def summary(v):
    v=np.asarray(v,float)
    return dict(mean=fmean(v),SEM=sem(v),n=np.isfinite(v).sum(axis=0))


def as_frame(a):
    return pd.DataFrame(dict(unit=a['repeat_id'],image=a['image'],label=a['labels'],noise=a['noise'],
        correct=a['correct'],D=a['D_s'],C=a['C'],C_raw=a['C_raw'],valid_C=a['valid_C'],
        valid_D=a['valid_D'],choice=a['choice']))


def unit_analysis(frame,classes):
    units=sorted(frame['unit'].unique());k=len(classes);U=len(units)
    c_noise=np.full((U,2,5),np.nan);c_noise_n=np.zeros((U,2,5),int)
    conf_accuracy=np.full((U,5),np.nan);conf_accuracy_n=np.zeros((U,5),int)
    conf_bin_C=np.full((U,5),np.nan)
    psych=np.full((U,2,5),np.nan);psych_n=np.zeros((U,2,5),int)
    thresholds=[];auc_overall=[];auc_condition=[];auc_raw=[];auc_condition_n=[]
    roc=[]
    timing=np.full((U,2,5),np.nan);caf=np.full((U,5),np.nan);caf_n=np.zeros((U,5),int)
    support=[];personal=[]
    for ui,u in enumerate(units):
        f=frame[frame.unit==u];fc=f[np.isfinite(f.C)];fd=f[np.isfinite(f.D)]
        threshold=float(fc.C.median());thresholds.append(threshold)
        bins=groupbin(fc.C.to_numpy())
        for b in range(5):
            q=fc.iloc[np.flatnonzero(bins==b)]
            if len(q):
                conf_accuracy[ui,b]=q.correct.mean()*100;conf_accuracy_n[ui,b]=len(q);conf_bin_C[ui,b]=q.C.mean()
        for oi,outcome in enumerate([True,False]):
            for ni,level in enumerate(LEVELS):
                q=fc[(fc.noise==level)&(fc.correct==outcome)]
                if len(q):c_noise[ui,oi,ni]=q.C.mean();c_noise_n[ui,oi,ni]=len(q)
            q=fd[fd.correct==outcome]
            if len(q):timing[ui,oi]=np.quantile(q.D,QUANTILES)*1000
        for gi,high in enumerate([True,False]):
            chosen=fc[fc.C>threshold] if high else fc[fc.C<=threshold]
            for ni,level in enumerate(LEVELS):
                q=chosen[chosen.noise==level]
                if len(q):psych[ui,gi,ni]=q.correct.mean()*100;psych_n[ui,gi,ni]=len(q)
        auc_overall.append(auroc(fc.correct,fc.C))
        fr=f[np.isfinite(f.C_raw)]
        auc_raw.append(auroc(fr.correct,fr.C_raw))
        conditional=[];cn=[];cell_caf=[]
        for label in range(k):
            for level in LEVELS:
                q=fc[(fc.label==label)&(fc.noise==level)]
                val=auroc(q.correct,q.C);conditional.append(val)
                cn.append([int(q.correct.sum()),int((~q.correct).sum())])
                qt=fd[(fd.label==label)&(fd.noise==level)]
                bv=np.full(5,np.nan)
                if len(qt)>=10:
                    qb=groupbin(qt.D.to_numpy())
                    for bi in range(5):
                        selected=qt.iloc[np.flatnonzero(qb==bi)]
                        if len(selected):bv[bi]=100*selected.correct.mean();caf_n[ui,bi]+=len(selected)
                cell_caf.append(bv)
        auc_condition.append(fmean(conditional));auc_condition_n.append(np.isfinite(conditional).sum())
        caf[ui]=fmean(cell_caf)
        roc.append(roccurve(fc.correct.to_numpy(),fc.C.to_numpy()))
        support.append(dict(unit=str(u),all_reports=len(f),primary_confidence=len(fc),
            before_C1_defined_confidence=len(fr),finite_D=len(fd),primary_correct=int(fc.correct.sum()),primary_error=int((~fc.correct).sum()),
            conditional_auc_defined_cells=int(np.isfinite(conditional).sum()),conditional_auc_total_cells=k*5,
            cell_correct_error_counts=cn))
        # Unit summaries for prespecified descriptive paired contrasts.
        noise_d=[];noise_c=[]
        for level in [68,92]:
            dc=[];cc=[]
            for lab in range(k):
                dc.append(f[(f.noise==level)&(f.label==lab)].D.mean())
                cc.append(fc[(fc.noise==level)&(fc.label==lab)].C.mean())
            noise_d.append(fmean(dc)*1000);noise_c.append(fmean(cc))
        personal.append(dict(unit=str(u),low_high_D_ms=noise_d,low_high_C=noise_c,
             correct_error_D_ms=[fd[fd.correct==o].D.mean()*1000 for o in [True,False]],
             correct_error_C=[fc[fc.correct==o].C.mean() for o in [True,False]]))
    grid, roc_summary = mean_roc(roc, auc_overall)
    return dict(unit_ids=[str(x) for x in units],
        C_by_noise_correct_error=summary(c_noise),C_by_noise_correct_error_units=c_noise,C_by_noise_correct_error_trial_n=c_noise_n,
        accuracy_by_confidence_quintile=summary(conf_accuracy),accuracy_by_confidence_quintile_units=conf_accuracy,
        accuracy_by_confidence_quintile_trial_n=conf_accuracy_n,mean_C_by_quintile=summary(conf_bin_C),
        psychometric_high_low_confidence=summary(psych),psychometric_high_low_units=psych,psychometric_trial_n=psych_n,
        high_low_median_thresholds=thresholds,
        AUROC2_overall=unit_bootstrap(auc_overall),AUROC2_condition_balanced=unit_bootstrap(auc_condition),
        AUROC2_before_C1=unit_bootstrap(auc_raw),AUROC2_overall_units=auc_overall,
        AUROC2_condition_balanced_units=auc_condition,AUROC2_before_C1_units=auc_raw,
        AUROC2_defined_cell_counts=auc_condition_n,
        ROC_grid=grid,ROC=roc_summary,
        D_quantiles_correct_error=summary(timing),D_quantiles_units=timing,
        D_p90_minus_p10_correct=unit_bootstrap(timing[:,0,4]-timing[:,0,0]),
        D_p90_minus_p10_error=unit_bootstrap(timing[:,1,4]-timing[:,1,0]),
        conditional_accuracy_D_quintile=summary(caf),conditional_accuracy_D_quintile_units=caf,
        conditional_accuracy_D_quintile_trial_n=caf_n,
        support=support,personal_contrasts=personal)


def paired_test(task,name,first,second,unit):
    x,y=np.asarray(first,float),np.asarray(second,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    d=y-x;res=ttest_rel(y,x);boot=unit_bootstrap(d)
    out=dict(task=task,contrast=name,unit=unit,n=len(d),difference_definition='second minus first',
        first_mean=x.mean(),second_mean=y.mean(),difference=d.mean(),CI95=boot['CI95'],
        t=res.statistic,df=len(d)-1,p_raw=res.pvalue,
        Cohen_dz=d.mean()/d.std(ddof=1),scope='Descriptive paired contrasts on frozen fitted cohort; not independent model validation.')
    PAIRED.append(out)


def add_tests(task,result):
    p=result['personal_contrasts']
    for key,title,unit,reverse in [('low_high_D_ms','92% minus68% departure','ms',False),
           ('low_high_C','92% minus68% confidence','confidence points',False),
           ('correct_error_D_ms','error minus correct departure','ms',False),
           ('correct_error_C','correct minus error confidence','confidence points',True)]:
        v=np.array([r[key] for r in p]);paired_test(task,title,v[:,1] if reverse else v[:,0],v[:,0] if reverse else v[:,1],unit)


def draw_line(ax,x,rec,color,label=None,light=False):
    y=np.asarray(rec['mean']);e=np.asarray(rec['SEM']);errorbar(ax,x,y,e,color,label)
    return y,e


def confidence_figure():
    fig,axs=plt.subplots(2,3,figsize=(173.8/25.4,150/25.4))
    fig.subplots_adjust(left=.10,right=.985,bottom=.14,top=.90,wspace=.53,hspace=.73)
    meta=[]
    for ti,(task,t) in enumerate(RESULTS.items()):
        for ci in range(3):
            ax=axs[ti,ci];series=[]
            for who in ['human','model']:
                q=t[who]
                if ci==0:
                    r=q['C_by_noise_correct_error']
                    for o in range(2):
                        rec={'mean':r['mean'][o],'SEM':r['SEM'][o]}
                        series.append(draw_line(ax,LEVELS+(-.14 if who=='human' else .14),rec,
                            COLOR[who] if o==0 else LIGHT[who],who.capitalize()+(' correct' if o==0 else ' error')))
                elif ci==1:
                    series.append(draw_line(ax,np.arange(1,6)+(-.025 if who=='human' else .025),
                        q['accuracy_by_confidence_quintile'],COLOR[who],who.capitalize()))
                else:
                    r=q['psychometric_high_low_confidence']
                    for o in range(2):
                        series.append(draw_line(ax,LEVELS+(-.14 if who=='human' else .14),
                            {'mean':r['mean'][o],'SEM':r['SEM'][o]},COLOR[who] if o==0 else LIGHT[who],
                            who.capitalize()+(' high' if o==0 else ' low')))
            ax.set_title(f'{len(t["classes"])} categories',pad=7)
            ax.set_ylabel('Confidence (0-100)' if ci==0 else 'Accuracy (%)')
            ax.set_xticks(np.arange(1,6) if ci==1 else LEVELS)
            if ti==1:ax.set_xlabel('Confidence quintile' if ci==1 else 'Replacement (%)')
            padded(ax,series,bounded=True);ax.yaxis.set_major_locator(MaxNLocator(4));panel(ax,ti*3+ci,x=-.24)
            if ti==0:ax.legend(fontsize=7,frameon=False,loc='best',handlelength=1.5,labelspacing=.25)
            meta.append(dict(task=task,panel=ci,limits=list(ax.get_ylim())))
    fig.text(.10,.055,'Left: correct/error. Middle: confidence ranks. Right: above/below each unit\'s median.',fontsize=7)
    fig.text(.10,.025,'Primary C1 support. Equal unit means; bars: participant SEM20 or native-repeat SEM10.',fontsize=7)
    FIGURES['confidence_signatures']=savefig(fig,'confidence_signatures',150)


@matplotlib.rc_context({'path.simplify': False})
def discrimination_figure():
    fig,axs=plt.subplots(2,3,figsize=(173.8/25.4,145/25.4))
    fig.subplots_adjust(left=.10,right=.985,bottom=.15,top=.91,wspace=.57,hspace=.72)
    for ti,(task,t) in enumerate(RESULTS.items()):
        ax=axs[ti,0]
        for who in ['human','model']:
            q=t[who];x=q['ROC_grid'];r=q['ROC']
            ax.plot(x, r['mean'], color=COLOR[who], label=who.capitalize(),
                    lw=1, zorder=4, clip_on=False, solid_capstyle='butt')
        ax.plot([0,1],[0,1],color='#AAB4BD',lw=.7,ls=':');ax.set(xlim=(0,1),ylim=(0,1),ylabel='True-positive rate',title=f'{len(t["classes"])} categories')
        if ti==1:ax.set_xlabel('False-positive rate')
        ax=axs[ti,1]
        for j,metric in enumerate(['AUROC2_overall','AUROC2_condition_balanced']):
            for who,shift in [('human',-.10),('model',.10)]:
                q=t[who][metric];x=j+shift;y=q['mean'];lo,hi=q['CI95']
                ax.errorbar([x],[y],yerr=[[y-lo],[hi-y]],fmt='o',markersize=2,color=COLOR[who],capsize=3,elinewidth=.8)
        ax.axhline(.5,color='#AAB4BD',ls=':',lw=.7);ax.set_xticks([0,1],['Overall','Within cells']);ax.set(ylabel='AUROC2',title=f'{len(t["classes"])} categories')
        vals=[r for who in ['human','model'] for metric in ['AUROC2_overall','AUROC2_condition_balanced'] for r in t[who][metric]['CI95']]
        lo,hi=min(vals+[.5]),max(vals+[.5]);ax.set_ylim(lo-.04,hi+.04)
        ax=axs[ti,2];s=t['availability']
        for key,color,label in [('human_C1_all',HUMAN,'Human C1/all'),('model_raw_all',MODEL,'Model C/all'),
                               ('model_C1_within_C1',LIGHT['model'],'Model C/C1')]:
            q=s[key];errorbar(ax,LEVELS,q['mean'],q['SEM'],color,label)
        ax.set_xticks(LEVELS);ax.set(ylabel='Defined confidence (%)',title=f'{len(t["classes"])} categories')
        if ti==1:ax.set_xlabel('Replacement (%)')
        ax.set_ylim(0,101)
        if ti==0:axs[ti,0].legend(frameon=False,fontsize=7);ax.legend(frameon=False,fontsize=7,loc='lower left',handlelength=1.3)
        for ci in range(3):panel(axs[ti,ci],ti*3+ci,x=-.25)
    fig.text(.10,.063,'ROC curves average participants or repeats. Points show mean AUROC2 with 95% bootstrap intervals.',fontsize=7)
    fig.text(.10,.033,'Within-cell estimates weight cells equally and require both correct and incorrect responses.',fontsize=7)
    fig.text(.10,.008,'Availability uses all retained trials (all) or eligible image trials (C1). Error bars show SEM.',fontsize=7)
    FIGURES['confidence_discrimination_availability']=savefig(fig,'confidence_discrimination_availability',145)


def timing_figure():
    fig,axs=plt.subplots(2,3,figsize=(173.8/25.4,142/25.4))
    fig.subplots_adjust(left=.105,right=.985,bottom=.15,top=.90,wspace=.55,hspace=.70)
    for ti,(task,t) in enumerate(RESULTS.items()):
        for ci in range(3):
            ax=axs[ti,ci];series=[]
            for who in ['human','model']:
                q=t[who]
                if ci<2:
                    r=q['D_quantiles_correct_error'];series.append(draw_line(ax,QUANTILES*100,
                        {'mean':r['mean'][ci],'SEM':r['SEM'][ci]},COLOR[who],who.capitalize()))
                else:
                    series.append(draw_line(ax,np.arange(1,6)+(-.025 if who=='human' else .025),
                        q['conditional_accuracy_D_quintile'],COLOR[who],who.capitalize()))
            ax.set_title(f'{len(t["classes"])} categories; '+(['correct','error','within cells'][ci]),pad=7)
            ax.set_ylabel('Departure time (ms)' if ci<2 else 'Accuracy among decisions (%)')
            ax.set_xticks(QUANTILES*100 if ci<2 else np.arange(1,6));padded(ax,series,bounded=ci==2)
            ax.yaxis.set_major_locator(MaxNLocator(4));panel(ax,ti*3+ci,x=-.26)
            if ti==1:ax.set_xlabel('Time percentile' if ci<2 else 'Departure-time quintile')
            if ti==0 and ci==0:ax.legend(frameon=False,fontsize=7)
    fig.text(.105,.063,'Quantiles use individual trials. Bars: human SEM (20); model native-repeat SEM (10).',fontsize=7)
    fig.text(.105,.034,'Conditional accuracy ranks D within category x noise; ties remain together. Model n = 9-10 in C.',fontsize=7)
    fig.text(.105,.007,'Defined cells are averaged equally. Empty rank bins and unresolved paths are reported in the data file.',fontsize=7)
    FIGURES['timing_distribution']=savefig(fig,'timing_distribution',142)


def mask_sensitivity_figure():
    fig,axs=plt.subplots(2,2,figsize=(173.8/25.4,125/25.4))
    fig.subplots_adjust(left=.11,right=.985,bottom=.19,top=.91,wspace=.37,hspace=.69)
    for ti,(task,t) in enumerate(RESULTS.items()):
        for wi,who in enumerate(['human','model']):
            ax=axs[ti,wi];q=t['availability_by_outcome'][who]
            for oi,outcome in enumerate(['Correct','Error']):
                errorbar(ax,LEVELS,q['mean'][oi],q['SEM'][oi],COLOR[who] if oi==0 else LIGHT[who],outcome)
            ax.set_title(f'{len(t["classes"])} categories; {who}',pad=7)
            ax.set_ylabel('Primary C1 eligible (%)' if who=='human' else 'Confidence defined (%)')
            ax.set_xticks(LEVELS);ax.set_ylim(0,101)
            if ti==1:ax.set_xlabel('Replacement (%)')
            if ti==0:ax.legend(frameon=False,fontsize=7,handlelength=1.6,loc='lower left')
            panel(ax,ti*2+wi,x=-.20)
    fig.text(.11,.10,'Human: primary confidence eligibility among DT3-retained reports, separated by final correctness.',fontsize=7)
    fig.text(.11,.067,'Model: raw confidence defined among all registered paths, separated by final correctness.',fontsize=7)
    fig.text(.11,.034,'Different denominators are intentional sensitivity diagnostics. Mean and SEM over 20 people / 10 repeats.',fontsize=7)
    FIGURES['confidence_mask_sensitivity']=savefig(fig,'confidence_mask_sensitivity',125)


def main():
    for task in ['3class','4class']:
        ref,a,h,meta=load_task(task)
        human=h.rename(columns={'subject':'unit'}).copy()
        anonymous={name:f'H{i+1:02}' for i,name in enumerate(sorted(human.unit.unique()))}
        human['unit']=human.unit.map(anonymous)
        model=as_frame(a)
        res=dict(classes=meta['classes'],human=unit_analysis(human,meta['classes']),model=unit_analysis(model,meta['classes']))
        c1=ref['confidence_C1_mask'][a['image']]
        available={};diagnostic={}
        for key,who in [('human_C1_all','human'),('model_raw_all','model'),('model_C1_within_C1','model')]:
            fr=human if who=='human' else model;v=[]
            for u in sorted(fr.unit.unique()):
                f=fr[fr.unit==u];out=[]
                for level in LEVELS:
                    f2=f[f.noise==level]
                    if key=='human_C1_all':out.append(100*np.isfinite(f2.C).mean())
                    elif key=='model_raw_all':out.append(100*np.isfinite(f2.C_raw).mean())
                    else:
                        f2=f2[ref['confidence_C1_mask'][f2.image.to_numpy()]]
                        out.append(100*np.isfinite(f2.C).mean())
                v.append(out)
            available[key]=summary(v)
        for who,fr in [('human',human),('model',model)]:
            groups=[]
            for label,keep in [('primary_confidence_defined',np.isfinite(fr.C)),('primary_confidence_undefined',~np.isfinite(fr.C)),
                               ('before_C1_defined',np.isfinite(fr.C_raw))]:
                q=fr[keep];groups.append(dict(group=label,n=len(q),accuracy_percent=100*q.correct.mean(),D_ms=q.D.mean()*1000))
            diagnostic[who]=groups
        res['availability']=available;res['availability_groups']=diagnostic
        by_outcome={}
        for who,fr in [('human',human),('model',model)]:
            v=np.full((fr.unit.nunique(),2,5),np.nan);counts=np.zeros(v.shape,int)
            for ui,u in enumerate(sorted(fr.unit.unique())):
                for oi,outcome in enumerate([True,False]):
                    for ni,level in enumerate(LEVELS):
                        f=fr[(fr.unit==u)&(fr.correct==outcome)&(fr.noise==level)]
                        counts[ui,oi,ni]=len(f)
                        if len(f):v[ui,oi,ni]=100*np.isfinite(f.C if who=='human' else f.C_raw).mean()
            by_outcome[who]=dict(**summary(v),unit_values=v,denominator_counts=counts)
        res['availability_by_outcome']=by_outcome
        res['model_timeouts']=dict(total=len(a['choice']),unresolved=int((a['choice']<0).sum()),
                by_noise=[dict(level=int(l),n=int((a['noise']==l).sum()),unresolved=int(((a['noise']==l)&(a['choice']<0)).sum())) for l in LEVELS])
        add_tests(task,res['human'])
        RESULTS[task]=res
        print(task,'AUC human/model',res['human']['AUROC2_overall']['mean'],res['model']['AUROC2_overall']['mean'],flush=True)
    order=np.argsort([x['p_raw'] for x in PAIRED]);adjusted=np.empty(len(PAIRED));last=0
    for rank,i in enumerate(order):last=max(last,(len(PAIRED)-rank)*PAIRED[i]['p_raw']);adjusted[i]=min(1,last)
    for p,q in zip(PAIRED,adjusted):p['p_Holm']=q
    confidence_figure();discrimination_figure();timing_figure();mask_sensitivity_figure()
    record=dict(roc_method='Union of empirical FPR knots with both limits at jumps, equal unit weights, half credit for ties',pandas_version=pd.__version__,date='2026-11-27',scope='Exploratory extensions of the existing fitted cohort and locked R10. No new neural runs or model parameter fits.',
        tasks=RESULTS,planned_human_paired_tests=PAIRED,paired_family='8 human paired contrasts; Holm across all8.',
        uncertainty='Means: SEM across 20 people or 10 actual native repeats (9 in one three-category CAF bin). AUROC2/difference CI: 4000 unit-bootstrap draws conditional on fixed images/fits/masks; model repeats are not new people.',
        confidence_policy='Primary frozen C1 and eligible fixed 50 ms native confidence. Raw sensitivity is pre-C1 within DT3-retained human reports, not the full raw acquisition.',
        confidence_quintiles='Within-person/repeat rank quintiles across primary-confidence-eligible trials. Equal ranks stay together; empty bins remain undefined.',
        high_low='Each person/repeat global primary C1 median; high strictly greater, low at/below. New diagnostic cuts; legacy gallery/group cuts unchanged.',
        AUC_caveat='AUROC2 measures diagnostic discrimination and depends on first-order accuracy/difficulty. Within-cell averages use available correct/error cells and report cell counts. No binary meta-d or probability calibration.',
        timing_policy='D only. Quantiles use real trial D separately for correct/error; CAF ranks within unit/category/noise and equally averages defined cells; timeouts have no D and are retained separately.',
        figures=FIGURES,source_files=PINS,builder_sha256=sha(__file__),new_neural_runs=0,changed_primary_masks=False)
    dump(OUT/'data/behavior_analysis.json',record)
    with (OUT/'data/behavior_paired_tests.csv').open('w',encoding='utf-8',newline='') as f:
        import csv
        keys=['task','contrast','unit','n','difference','t','df','p_raw','p_Holm','Cohen_dz']
        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader()
        for row in PAIRED:wr.writerow({k:row[k] for k in keys})
    print('Saved behavior outputs',flush=True)


if __name__=='__main__':main()
