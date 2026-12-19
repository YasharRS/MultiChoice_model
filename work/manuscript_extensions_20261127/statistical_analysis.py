"""Exploratory crossed-effects human analyses of the frozen DT3+C1 cohort.

No neural runs, neural parameter changes, reader fitting, or acceptance changes.
Logistic mixed model: mean-field variational Bayes (credible intervals).
Gaussian mixed models: exact marginal REML with independent variance components
and asymptotic Wald intervals. Secondary RM ANOVA uses participant-cell means.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from common import *
from scipy import sparse, linalg, optimize, special
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
import warnings,time
import patsy

RNG=np.random.default_rng(2026112709)
FILES=[]


def designs(h,k,outcome=False):
    """Saturated category x five-level noise; optional correctness x noise."""
    c=h.label.to_numpy(int);lev=np.searchsorted(LEVELS,h.noise.to_numpy())
    X=np.eye(k*5)[c*5+lev]
    names=[f'{cat}:replacement{int(level)}' for cat in range(k) for level in LEVELS]
    if outcome:
        X=np.column_stack([X,np.eye(5)[lev]*h.correct.to_numpy(float)[:,None]])
        names+= [f'correct:replacement{int(level)}' for level in LEVELS]
    subjects=h.subject.astype('category').cat.codes.to_numpy()
    views=h.source_view.astype('category').cat.codes.to_numpy()
    objects=h.object.astype('category').cat.codes.to_numpy()
    n=len(h);rows=np.arange(n)
    blocks=[];ident=[];ranges={};col=0
    for name,idx,value in [
        ('participant_intercept',subjects,np.ones(n)),
        ('participant_linear_noise_slope',subjects,(h.noise.to_numpy()-80)/12),
        ('source_view_intercept',views,np.ones(n)),
        ('source_object_intercept',objects,np.ones(n))]:
        width=int(idx.max())+1
        blocks.append(sparse.csr_matrix((value,(rows,idx)),shape=(n,width)))
        ranges[name]=[col,col+width];col+=width
        ident.extend([len(ranges)-1]*width)
    Z=sparse.hstack(blocks,format='csr')
    return X,names,Z,np.array(ident,int),ranges


def contrast_vectors(k,p,outcome_q=0):
    a=np.zeros(p);b=np.zeros(p)
    for c in range(k):a[c*5+4]+=1/k;a[c*5]-=1/k
    if p>k*5:
        a[k*5+4]+=outcome_q;a[k*5]-=outcome_q
        b[k*5:]=.2
    return a,b


def gaussian_reml(y,X,Z,ident,ranges):
    """Profile exact REML through Woodbury; N x N matrices are never formed."""
    n,p=X.shape;q=Z.shape[1]
    xx=X.T@X;xy=X.T@y;yy=y@y
    zt=Z.T.tocsr();zz=(zt@Z).toarray();zx=np.asarray(zt@X);zy=np.asarray(zt@y)
    eye=np.eye(q)
    def compute(lograt,detail=False):
        try:
            w=np.sqrt(np.exp(lograt)[ident])
            G=zz*w[:,None]*w[None,:]+eye
            cg=linalg.cho_factor(G,lower=True,check_finite=False)
            B=zx*w[:,None];d=zy*w
            solved=linalg.cho_solve(cg,np.column_stack([B,d]),check_finite=False)
            H=xx-B.T@solved[:,:p]
            ch=linalg.cho_factor(H,lower=True,check_finite=False)
            t=xy-B.T@solved[:,p]
            beta=linalg.cho_solve(ch,t,check_finite=False)
            rss=yy-d@solved[:,p]-beta@t
            if rss<=0:return 1e100
            s2=rss/(n-p)
            logdetG=2*np.log(np.diag(cg[0])).sum()
            logdetH=2*np.log(np.diag(ch[0])).sum()
            nll=.5*((n-p)*(np.log(2*np.pi)+1+np.log(s2))+logdetG+logdetH)
            if detail:
                cov=s2*linalg.cho_solve(ch,np.eye(p),check_finite=False)
                u=w*linalg.cho_solve(cg,w*(zy-zx@beta),check_finite=False)
                residual=y-X@beta-Z@u
                return nll,beta,cov,s2,residual,u
            return nll
        except (linalg.LinAlgError,ValueError):return 1e100
    starts=[np.array([0.,-2.,-2.,-3.]),np.array([-1.,-3.,-1.,-2.])]
    fits=[]
    for start in starts:
        result=optimize.minimize(compute,start,method='L-BFGS-B',bounds=[(-14,8)]*4,
                                 options={'maxiter':200,'ftol':1e-10,'gtol':1e-5})
        fits.append(result)
    fit=min(fits,key=lambda r:r.fun)
    nll,beta,cov,s2,residual,u=compute(fit.x,True)
    return dict(beta=beta,cov=cov,residual=residual,
        diagnostics=dict(converged=bool(fit.success),optimizer_message=str(fit.message),
            negative_REML_loglik=float(nll),optimizer_iterations=int(fit.nit),
            alternative_start_objective_difference=float(max(x.fun for x in fits)-min(x.fun for x in fits)),
            residual_SD=float(np.sqrt(s2)),random_SD={name:float(np.sqrt(s2*np.exp(fit.x[j]))) for j,name in enumerate(ranges)},
            log_variance_ratios=fit.x,variance_components_near_boundary=[name for j,name in enumerate(ranges) if fit.x[j]<-13.9],
            conditional_residual_skew=float(stats.skew(residual)),conditional_residual_excess_kurtosis=float(stats.kurtosis(residual)),
            non_Gaussian_tail_warning=bool(abs(stats.skew(residual))>1 or stats.kurtosis(residual)>3),
            inference='Asymptotic Wald intervals conditional on REML-estimated variance components; no small-cluster df correction.',
            recommended_use='Exploratory supplementary effect estimates; use participant-level sensitivity analyses and do not treat the fitted cohort as independent validation.',
            random_effects='Independent participant intercept and linear noise slope, source-view intercept and source-object intercept.'))


def wald(beta,cov,R):
    R=np.atleast_2d(R);v=R@cov@R.T;delta=R@beta;df=int(np.linalg.matrix_rank(v))
    stat=float(delta@np.linalg.pinv(v)@delta)
    return dict(statistic_chi2=stat,df=df,p=float(stats.chi2.sf(stat,df)))


def omnibus(beta,cov,k):
    p=len(beta)
    # Noise main effect, equal category weighting, correctness at zero if present.
    rn=[]
    for j in range(1,5):
        r=np.zeros(p)
        for c in range(k):r[c*5+j]+=1/k;r[c*5]-=1/k
        rn.append(r)
    # Interaction is difference between each category's noise contrast and first category.
    ri=[]
    for c in range(1,k):
        for j in range(1,5):
            r=np.zeros(p);r[c*5+j]=1;r[c*5]=-1;r[j]=-1;r[0]=1;ri.append(r)
    ans=dict(noise_main=wald(beta,cov,rn),noise_by_category=wald(beta,cov,ri))
    if p>k*5:
        ro=np.zeros((4,p))
        for j in range(1,5):ro[j-1,k*5+j]=1;ro[j-1,k*5]=-1
        ans['noise_by_correctness']=wald(beta,cov,ro)
    return ans


def gg_epsilon(data):
    n,d=data.shape
    if d<=1:return 1.
    cov=np.cov(data,rowvar=False,ddof=1)
    tr=np.trace(cov);den=d*np.trace(cov@cov)
    return float(np.clip(tr*tr/den,1/d,1)) if den>0 else 1.


def rm_anova(h,endpoint,k):
    y=np.full((20,k,5),np.nan)
    subjects=sorted(h.subject.unique())
    for i,s in enumerate(subjects):
        for c in range(k):
            for j,level in enumerate(LEVELS):
                v=h.loc[(h.subject==s)&(h.label==c)&(h.noise==level),endpoint].dropna().to_numpy(float)
                if len(v):y[i,c,j]=v.mean()
    complete=np.isfinite(y).all(axis=(1,2));y=y[complete];n=len(y)
    assert n>=3
    # Orthogonal Helmert contrasts isolate each repeated-measures effect.
    ha=linalg.helmert(k,full=False);hb=linalg.helmert(5,full=False)
    matrices={'category':np.einsum('ac,ncl->nal',ha,y).mean(axis=2)*np.sqrt(5),
              'noise':np.einsum('bl,ncl->ncb',hb,y).mean(axis=1)*np.sqrt(k),
              'noise_by_category':np.einsum('ac,ncl,bl->nab',ha,y,hb).reshape(n,-1)}
    results=[]
    for effect,values in matrices.items():
        df1=values.shape[1];mean=values.mean(axis=0)
        ss_effect=n*np.dot(mean,mean);ss_error=((values-mean)**2).sum()
        df2=(n-1)*df1;F=(ss_effect/df1)/(ss_error/df2)
        eps=gg_epsilon(values)
        results.append(dict(effect=effect,F=float(F),df1=df1,df2=df2,epsilon_GG=eps,
             corrected_df1=df1*eps,corrected_df2=df2*eps,p_GG=float(stats.f.sf(F,df1*eps,df2*eps)),
             partial_eta_squared=float(ss_effect/(ss_effect+ss_error))))
    return dict(endpoint=endpoint,participants=n,excluded_incomplete_participants=20-n,
        design=f'Within-participant category({k}) x replacement(5), complete participant-cell means',
        role='Secondary sensitivity analysis; binary accuracy is primarily evaluated by logistic mixed model.',results=results)


def gaussian_fit(h,endpoint,k):
    subset=h.dropna(subset=[endpoint]).copy()
    if endpoint=='D':subset=subset[subset.D>0];y=np.log(subset.D.to_numpy(float))
    else:y=subset.C.to_numpy(float)
    X,names,Z,ident,ranges=designs(subset,k,True)
    fit=gaussian_reml(y,X,Z,ident,ranges);beta,cov=fit['beta'],fit['cov']
    q=float(subset.correct.mean());rn,rc=contrast_vectors(k,len(beta),q)
    effects=[]
    for label,r in [('92_minus_68_adjusted',rn),('correct_minus_error_adjusted',rc)]:
        value=float(r@beta);se=float(np.sqrt(r@cov@r));ci=np.array([value-1.96*se,value+1.96*se])
        effects.append(dict(contrast=label,estimate=value,SE=se,CI95=ci,
             estimate_display=float(np.expm1(value)*100) if endpoint=='D' else value,
             CI95_display=np.expm1(ci)*100 if endpoint=='D' else ci,
             display_units='Percent change in geometric departure time' if endpoint=='D' else 'Confidence points',
             p_Wald=float(2*stats.norm.sf(abs(value/se)))))
    om=omnibus(beta,cov,k)
    # Noise omnibus with correctness standardized to a common observed fraction.
    rn_all=[]
    for level in range(1,5):
        r=np.zeros(len(beta))
        for c in range(k):r[c*5+level]+=1/k;r[c*5]-=1/k
        r[k*5+level]+=q;r[k*5]-=q;rn_all.append(r)
    om['noise_main_adjusted']=wald(beta,cov,rn_all)
    result=dict(endpoint=endpoint,model_family='Gaussian crossed-effects linear mixed model',fit_method='REML',
        outcome_scale='log seconds' if endpoint=='D' else '0-100 confidence report',nobs=len(subset),
        participants=subset.subject.nunique(),source_views=subset.source_view.nunique(),source_objects=subset.object.nunique(),
        fixed_structure='category x replacement + correctness x replacement',
        random_structure=list(ranges),fixed_names=names,beta=beta,covariance=cov,
        effects=effects,omnibus=om,diagnostics=fit['diagnostics'],
        correctness_is_observed_not_randomized=True,
        contrast_standardization=f'Equal category weights; noise contrast uses common observed correctness fraction {q:.8f}. Outcome contrast equally averages five levels.',
        confidence_boundary_counts={str(v):int((subset.C==v).sum()) for v in [0,100]} if endpoint=='C' else None)
    if endpoint=='D':
        result['observed_time_diagnostics']=dict(minimum_seconds=float(subset.D.min()),
            count_below_100_ms=int((subset.D<.1).sum()),count_below_200_ms=int((subset.D<.2).sum()),
            mask_policy='All positive departure times from the frozen approved human mask retained. No new tail-based exclusions introduced.')
    if endpoint=='C':
        lower=np.mean((X@beta)<0);upper=np.mean((X@beta)>100)
        result['fixed_prediction_outside_0_100_fraction']=float(lower+upper)
        result['diagnostics']['bounded_scale_sensitivity_required']=bool(lower+upper>0 or abs(fit['diagnostics']['conditional_residual_skew'])>1)
    return result


def logistic_fit(h,k):
    _,_,Z,ident,ranges=designs(h,k,False)
    frame=h.copy()
    categories=frame.sort_values('label').category.unique().tolist()
    frame['category']=pd.Categorical(frame.category,categories=categories)
    frame['noise_factor']=pd.Categorical(frame.noise,categories=LEVELS.tolist())
    fixed=patsy.dmatrix('1 + category * noise_factor',frame,return_type='dataframe')
    X=fixed.to_numpy(float);names=fixed.columns.tolist()
    grid=pd.DataFrame([(c,int(level)) for c in categories for level in LEVELS],columns=['category','noise'])
    grid['category']=pd.Categorical(grid.category,categories=categories)
    grid['noise_factor']=pd.Categorical(grid.noise,categories=LEVELS.tolist())
    cellX=np.asarray(patsy.build_design_matrices([fixed.design_info],grid)[0])
    model=BinomialBayesMixedGLM(h.correct.to_numpy(int),X,Z,ident,vcp_p=.5,fe_p=2)
    np.random.seed(20261127+k)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit=model.fit_vb(fit_method='BFGS',minim_opts={'maxiter':700,'gtol':1e-5},verbose=False)
    mu,sd=fit.fe_mean,fit.fe_sd
    draws=RNG.normal(mu,sd,(20000,len(mu)))
    rn=(cellX.reshape(k,5,-1)[:,-1,:]-cellX.reshape(k,5,-1)[:,0,:]).mean(axis=0)
    delta=float(rn@mu);v=float(np.sqrt(np.sum((rn*sd)**2)))
    # Population-averaged probabilities integrate all four random effects.
    # expit(X beta) at zero random effects is deliberately not called marginal.
    nodes,weights=np.polynomial.hermite.hermgauss(40)
    weights=weights/np.sqrt(np.pi)
    logsd=RNG.normal(fit.vcp_mean,fit.vcp_sd,(len(draws),4))
    variances=np.exp(2*logsd)
    znoise=(grid.noise.to_numpy()-80)/12
    cell_variance=variances[:,0,None]+variances[:,1,None]*znoise[None,:]**2+variances[:,2,None]+variances[:,3,None]
    cell_eta=draws@cellX.T
    population_probs=np.zeros_like(cell_eta)
    for node,weight in zip(nodes,weights):
        population_probs+=weight*special.expit(cell_eta+np.sqrt(2*cell_variance)*node)
    population_probs=population_probs.reshape(len(draws),k,5).mean(axis=1)
    population_diff=(population_probs[:,-1]-population_probs[:,0])*100
    # Posterior in-sample fitted probabilities include the estimated RE means
    # and their mean-field posterior uncertainty; this is a calibration check.
    eta=X@mu+Z@fit.vc_mean
    eta_var=X**2@sd**2+Z.power(2)@(fit.vc_sd**2)
    fitted_probability=np.zeros(len(h))
    for node,weight in zip(nodes,weights):
        fitted_probability+=weight*special.expit(eta+np.sqrt(2*eta_var)*node)
    cell_diagnostics=[]
    for row in grid.itertuples():
        mask=(h.category.to_numpy()==row.category)&(h.noise.to_numpy()==row.noise)
        cell_diagnostics.append(dict(category=str(row.category),replacement=int(row.noise),n=int(mask.sum()),
            observed_accuracy=float(h.correct.to_numpy()[mask].mean()),
            posterior_fitted_accuracy=float(fitted_probability[mask].mean()),
            zero_random_effect_probability=float(special.expit(cellX[row.Index]@mu))))
    calibration_errors=np.array([c['posterior_fitted_accuracy']-c['observed_accuracy'] for c in cell_diagnostics])
    calibration_n=np.array([c['n'] for c in cell_diagnostics])
    return dict(endpoint='accuracy',model_family='Logistic crossed-effects generalized linear mixed model',
        fit_method='Mean-field variational Bayes; independent normal fixed effects, log-normal random SD components',
        priors=dict(fixed_effect_SD=2.,log_random_SD_prior_SD=.5),nobs=len(h),participants=h.subject.nunique(),
        source_views=h.source_view.nunique(),source_objects=h.object.nunique(),fixed_structure='category x replacement',
        random_structure=list(ranges),fixed_names=names,beta_mean=mu,beta_posterior_SD=sd,
        fixed_parameterization='Treatment contrasts with a common intercept; independent Normal(0,2) priors on these coefficients.',
        random_SD_median={name:float(np.exp(fit.vcp_mean[j])) for j,name in enumerate(ranges)},
        effects=[dict(contrast='92_versus_68_equal_category_mean_log_odds',estimate_display=float(np.exp(delta)),
            CI95_display=np.exp([delta-1.96*v,delta+1.96*v]),display_units='Conditional accuracy odds ratio',
            interval_type='Approximate 95% posterior credible interval, not a frequentist confidence interval',
            log_odds_contrast=delta,log_odds_SD=v,odds_ratio=float(np.exp(delta)),
            odds_ratio_CrI95=np.exp([delta-1.96*v,delta+1.96*v]),
            population_averaged_accuracy_difference_pp=float(population_diff.mean()),
            population_averaged_accuracy_difference_pp_CrI95=np.quantile(population_diff,[.025,.975]),
            probability_standardization='Equal category weights; Gauss-Hermite integration over independent participant intercept, participant noise slope, source view, and source object populations. Posterior uncertainty in fixed effects and random SDs included under the VB factorization.',
            population_probabilities_mean_by_noise=population_probs.mean(axis=0),
            population_probabilities_CrI95_by_noise=np.quantile(population_probs,[.025,.975],axis=0))],
        diagnostics=dict(converged=bool(fit.optim_retvals.success),optimizer_message=str(fit.optim_retvals.message),
            optimizer_iterations=int(fit.optim_retvals.nit),max_abs_gradient=float(np.max(np.abs(fit.optim_retvals.jac))),
            warnings=[str(w.message) for w in caught],
            in_sample_calibration=dict(cell_results=cell_diagnostics,
                weighted_cell_RMSE_pp=float(100*np.sqrt(np.average(calibration_errors**2,weights=calibration_n))),
                maximum_abs_cell_error_pp=float(100*np.max(abs(calibration_errors))),
                fitted_overall_accuracy=float(fitted_probability.mean()),observed_overall_accuracy=float(h.correct.mean()),
                interpretation='In-sample calibration using posterior participant/view/object effects; not independent predictive validation.'),
            caveat='Mean-field posterior factorization omits coefficient covariance and can underestimate posterior uncertainty. No frequentist p values are derived from this fit.'))


def effect_plot(tasks):
    fig,axes=plt.subplots(1,3,figsize=(173.8/25.4,88/25.4))
    fig.subplots_adjust(left=.14,right=.985,bottom=.27,top=.82,wspace=.82)
    for j,endpoint in enumerate(['accuracy','D','C']):
        ax=axes[j]
        for row,(task,result) in enumerate(tasks.items()):
            item=result['mixed_models'][endpoint]['effects'][0]
            point=item['estimate_display'];ci=np.asarray(item['CI95_display'])
            ax.errorbar(point,1-row,xerr=np.array([[point-ci[0]],[ci[1]-point]]),fmt='o',markersize=2,
                        color=HUMAN,elinewidth=.8,capsize=3,capthick=.8)
        ax.axvline(1 if endpoint=='accuracy' else 0,color='#7D8792',lw=.7,ls=':')
        ax.set_yticks([1,0],['3 categories','4 categories'])
        ax.set_ylim(-.5,1.5)
        ax.set_title(['Accuracy','Departure time','Confidence'][j])
        ax.set_xlabel(['Odds ratio','Change (%)','Difference (points)'][j])
        if endpoint=='accuracy':
            ax.set_xscale('log')
            ax.set_xticks([.1,.2,.5,1],['0.1','0.2','0.5','1'])
            ax.minorticks_off()
        panel(ax,j,x=-.25)
    fig.text(.05,.12,'92% versus 68% replacement. Adjusted human mixed-model effects; exploratory.',fontsize=7)
    fig.text(.05,.06,'Accuracy: approximate 95% credible interval. Time/confidence: asymptotic 95% Wald CI.',fontsize=7)
    FILES.append(savefig(fig,'stats_adjusted_noise_effects',88))


def main():
    began=time.time();tasks={}
    for task in ['3class','4class']:
        print('Loading',task,flush=True)
        ref,a,h,meta=load_task(task);k=len(ref['classes'])
        result=dict(task=task,mixed_models={},secondary_RM_ANOVA={},human_rows=len(h),human_confidence_rows=int(h.C.notna().sum()))
        for endpoint in ['D','C']:
            print('REML',task,endpoint,flush=True);start=time.time()
            result['mixed_models'][endpoint]=gaussian_fit(h,endpoint,k)
            print('finished',endpoint,'seconds',round(time.time()-start,1),result['mixed_models'][endpoint]['diagnostics'],flush=True)
            result['secondary_RM_ANOVA'][endpoint]=rm_anova(h,endpoint,k)
        h['accuracy_percent']=h.correct.astype(float)*100
        result['secondary_RM_ANOVA']['accuracy']=rm_anova(h,'accuracy_percent',k)
        print('LogisticVB',task,flush=True);start=time.time()
        result['mixed_models']['accuracy']=logistic_fit(h,k)
        print('finished logistic seconds',round(time.time()-start,1),result['mixed_models']['accuracy']['diagnostics'],flush=True)
        tasks[task]=result
        dump(OUT/'data'/f'statistics_{task}.json',result)
    # Holm across twelve exploratory Gaussian omnibus hypotheses.
    entries=[]
    for task,r in tasks.items():
        for endpoint in ['D','C']:
            for effect in ['noise_main_adjusted','noise_by_category','noise_by_correctness']:
                e=r['mixed_models'][endpoint]['omnibus'][effect];entries.append((task,endpoint,effect,e))
    order=np.argsort([e[3]['p'] for e in entries]);last=0.;m=len(entries)
    for rank,i in enumerate(order):
        p=min(1.,(m-rank)*entries[i][3]['p']);last=max(last,p);entries[i][3]['p_Holm_12']=last
    for task,result in tasks.items():
        dump(OUT/'data'/f'statistics_{task}.json',result)
    effect_plot(tasks)
    rows=[]
    for task,r in tasks.items():
        for endpoint,f in r['mixed_models'].items():
            for e in f['effects']:
                rows.append(dict(task=task,endpoint=endpoint,contrast=e['contrast'],estimate=e['estimate_display'],
                    lower95=e['CI95_display'][0],upper95=e['CI95_display'][1],units=e['display_units'],
                    method=f['fit_method'],p_Wald=e.get('p_Wald')))
    pd.DataFrame(rows).to_csv(OUT/'data/statistics_effects.csv',index=False)
    final=dict(date='2026-11-27',scope='Exploratory supplementary analyses of the already-inspected fitted human cohort. No independent validation claimed.',
        tasks=tasks,figures=FILES,source_files=PINS,builder_sha256=sha(__file__),elapsed_seconds=time.time()-began,
        primary_model_success_unchanged=True,new_native_runs=0,new_neural_parameter_fits=0,
        paired_contrasts='Eight participant-paired planned contrasts and Holm family are produced separately by the behavior analysis.',
        multiple_testing='Holm over12 Gaussian mixed-model omnibus hypotheses (2tasks x2endpoints x3effects). RMANOVA is explicitly secondary sensitivity, not a second confirmatory test family.',
        inferential_units='20 participants with crossed source-view/object dependence; 10 model seeds are not20 paired human units.',
        no_personal_identifiers_exported=True)
    dump(OUT/'data/statistics_summary.json',final)
    print('ALL STATISTICS COMPLETE',round(time.time()-began,1),flush=True)


if __name__=='__main__':main()
