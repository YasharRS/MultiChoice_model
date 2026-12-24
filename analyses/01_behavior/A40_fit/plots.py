"""Generate the A40 public vector figures using only the released summaries."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from importlib import import_module
style = import_module('05_neural.A38_transfer.plots')
style.mpl.rcParams['svg.hashsalt'] = 'R10-fit-human'
axis, matrix, sheet, export = style.axis, style.matrix, style.sheet, style.export
TASKS, CATS, LEVELS = style.TASKS, style.CATS, style.LEVELS
HUMAN, WANG = '#1A1A1A','#397DB8'
TEAL, RUST, GRAY, INK = style.TEAL, style.RUST, style.GRAY, style.INK
COLORS = [HUMAN,WANG]
KEYS = ['accuracy_pct','departure_ms','confidence']
SHORT = ['Accuracy','Time','Confidence']
NAMES = ['Three choices','Four choices']


def table(src,name,task):
    f = pd.read_csv(src/(name+'.csv'),dtype={'replacement_pct':str})
    return f[f.task==task].reset_index(drop=True)


def panel(fig,i,j,title):
    return axis(fig,i,11+54*j,'ABCDEF'[2*j+i],NAMES[i]+'   /   '+title,30)


def legend(a,loc='upper left',cols=1):
    a.legend(frameon=False,ncol=cols,loc=loc,borderaxespad=.12,handlelength=1.35,
             labelspacing=.22,columnspacing=1.12,handletextpad=.46,fontsize=7.6)


def level(a,ylabel):
    a.set(xticks=LEVELS,xlim=(66,94),xlabel='Replacement (%)',ylabel=ylabel)


def rule(a,at=0):
    a.axhline(at,color='#6B7D89',ls='--',lw=.72,zorder=1)


def series(a,y,label,c,err=None):
    a.errorbar(LEVELS,y,yerr=err,lw=1.05,elinewidth=.8,capsize=3,capthick=.8,
               label=label,color=c,zorder=4)


def groups(a,names,rows,colors,labels,errors=None):
    w = .74/len(rows)
    for j,(values,c,label) in enumerate(zip(rows,colors,labels)):
        a.bar(np.arange(len(names))+w*(j-(len(rows)-1)/2),values,width=w,color=c,label=label,
              yerr=None if errors is None else errors[j],
              error_kw={'lw':.8,'capsize':3,'capthick':.8,'ecolor':'#8297AC'})
    a.set(xticks=np.arange(len(names)),xticklabels=names,xlim=(-.55,len(names)-.45))


def intervals(f,key):
    return np.array([f[key]-f.lower95,f.upper95-f[key]])


def profiles(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        frame = table(src,'profiles',task)
        for j,name in enumerate(KEYS):
            a = panel(fig,i,j,['Accuracy','Cursor departure','Confidence'][j])
            g = frame[frame.metric==name]
            for key,c in zip(['human','wang'],COLORS):
                series(a,g[key],key.title(),c,g[key+'_sem'])
            level(a,['Correct (%)','Departure (ms)','Confidence (0–100)'][j])
            low = min((g[key]-g[key+'_sem']).min() for key in ['human','wang'])
            high = max((g[key]+g[key+'_sem']).max() for key in ['human','wang'])
            span = high-low
            a.set_ylim(low-.1*span,high+.24*span)
            legend(a,'upper left' if j==1 else 'upper right',2)
    export(fig,out,'profiles')


def condition_grid(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        cells = table(src,'fit_cells',task)
        for j,name in enumerate(KEYS):
            a = panel(fig,i,j,['Accuracy (pp)','Departure (ms)','Confidence (points)'][j])
            grid = cells.pivot(index='category',columns='replacement_pct',values=name+'_gap')
            values = grid.loc[CATS[i],list(map(str,LEVELS))].values
            assert abs(values).max()<=[20,110,21][j]
            matrix(a,values,LEVELS,[s.title() for s in CATS[i]],[20,110,21][j],1)
            a.set_xlabel('Replacement (%)')
    export(fig,out,'residuals')


def diagnostics(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        g = table(src,'fit_summary',task).set_index('metric').loc[KEYS]
        a = panel(fig,i,0,'Reference margins')
        rule(a,1)
        for j,(col,label,color,mark) in enumerate([('mae','MAE',WANG,'o'),
                ('upper_one_sided95','Fixed images',TEAL,'s'),
                ('object_upper_one_sided95','With objects',RUST,'^')]):
            a.scatter(np.arange(3)+(j-1)*.19,g[col]/g.margin,s=18,color=color,marker=mark,label=label)
        a.set(xticks=range(3),xticklabels=SHORT,ylim=(0,2.13),xlim=(-.5,2.5),
              yticks=[0,.5,1,1.5,2],ylabel='Error / margin')
        legend(a,'upper left',3)
        a = panel(fig,i,1,'Simple references')
        b = table(src,'benchmarks',task).pivot(index='metric',columns='predictor',values='mae').loc[KEYS]
        groups(a,SHORT,[b[col]/g.margin for col in ['wang','constant','other_categories']],
               [WANG,GRAY,TEAL],['Wang','Median','Other categories'])
        rule(a,1)
        a.set(ylabel='MAE / margin',ylim=(0,1.87))
        legend(a,'upper left',3)
        a = panel(fig,i,2,'Sources of error')
        f = table(src,'residual_components',task)
        top = np.zeros(3)
        for c,label,color in [('grand','Bias',GRAY),('level','Level',WANG),
                              ('category','Category',TEAL),('interaction','Interaction',RUST)]:
            v = f[f.component==c].set_index('metric').loc[KEYS].squared_error_pct.to_numpy()
            a.bar(range(3),v,bottom=top,color=color,width=.63,label=label)
            top += v
        a.set(ylabel='Squared error (%)',xticks=range(3),xticklabels=SHORT,ylim=(0,147),yticks=[0,25,50,75,100])
        legend(a,'upper left',2)
    export(fig,out,'diagnostics')


def choices(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        g = table(src,'coverage_summary',task).iloc[1:]
        a = panel(fig,i,0,'Accuracy difference')
        rule(a)
        series(a,g.all_gap_pp,'All paths',WANG)
        series(a,g.resolved_gap_pp,'Resolved',TEAL)
        a.set_ylim(-6,13)
        level(a,'Wang − human (pp)')
        legend(a,'upper left',2)
        a = panel(fig,i,1,'No choice by deadline')
        a.bar(LEVELS,g.timeout_pct,width=3.5,color=RUST)
        a.set_ylim(0,17)
        level(a,'Unresolved paths (%)')
        a = panel(fig,i,2,'Full response distribution')
        series(a,g.choice_tv_pp,'All outcomes',TEAL)
        series(a,g.all_mae_pp,'Accuracy only',WANG)
        level(a,'Mean distance (pp)')
        a.set_ylim(0,26)
        legend(a,'upper left',2)
    export(fig,out,'choices')


def timing(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = table(src,'distributions_timing',task)
        a = panel(fig,i,0,'Departure percentiles')
        for p,color in zip(['human','wang'],COLORS):
            x = f[(f.population==p)&(f.outcome=='all')&(f.replacement_pct=='all')].iloc[0]
            a.plot([10,30,50,70,90],[x[f'p{q}_ms'] for q in [10,30,50,70,90]],
                   color=color,label=p.title())
        a.set(xlabel='Percentile',xticks=[10,30,50,70,90],ylabel='Departure (ms)')
        a.margins(y=.12)
        legend(a,'upper left',2)
        a = panel(fig,i,1,'Width from P10 to P90')
        w = f[(f.replacement_pct=='all')&(f.outcome!='all')]
        vals = [w[w.population==p].set_index('outcome').loc[['correct','error']] for p in ['human','wang']]
        groups(a,['Correct','Error'],[v.width_ms for v in vals],COLORS,['Human','Wang'],
               [intervals(v,'width_ms') for v in vals])
        a.set(ylabel='Width (ms)',ylim=(0,1420))
        legend(a,'upper left',2)
        a = panel(fig,i,2,'Slow minus fast accuracy')
        d = table(src,'distributions_gaps',task)
        for p,color in zip(['human','wang'],COLORS):
            mask = 'expected_ties' if i==0 else 'midrank'
            v = d[(d.population==p)&(d.replacement_pct!='all')&(d.method==mask)]
            series(a,v.slow_minus_fast_pp,p.title(),color,intervals(v,'slow_minus_fast_pp'))
        level(a,'Accuracy gap (pp)')
        rule(a)
        a.set_ylim(-44,17)
        legend(a,'upper left',2)
    export(fig,out,'timing')


def confidence(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = table(src,'distributions_confidence',task)
        g = f[(f.replacement_pct=='all')&(f.screen=='C1')].set_index('population')
        a = panel(fig,i,0,'Confidence by outcome')
        groups(a,['Correct','Error'],[g.loc[p,['correct_mean','error_mean']].values.astype(float)
                                      for p in ['human','wang']],COLORS,['Human','Wang'])
        a.set(ylabel='Confidence (0–100)',ylim=(0,106))
        legend(a,'upper left',2)
        a = panel(fig,i,1,'Separating correct and error')
        b = table(src,'distributions_auc',task)
        for j,(p,c) in enumerate(zip(['human','wang'],COLORS)):
            u = b[b.population==p].set_index('analysis').loc[['overall','within_condition','within_before_C1']]
            a.errorbar(np.arange(3)+.18*(j-.5),u['mean'],yerr=intervals(u,'mean'),label=p.title(),
                       fmt='o',ms=4,lw=.8,capsize=3,capthick=.8,color=c)
        a.set(xticks=[0,1,2],xticklabels=['Pooled','Within','Within, no C1'],xlim=(-.47,2.55),
              ylabel='AUROC2',ylim=(.46,.99),yticks=[.5,.6,.7,.8,.9])
        rule(a,.5)
        legend(a,'upper left',2)
        a = panel(fig,i,2,'Eligible confidence reports')
        s = table(src,'fit_cells',task).groupby('replacement_pct',sort=True).sum(numeric_only=True)
        series(a,100*s.human_confidence/s.human_trials,'Human',HUMAN)
        series(a,100*s.wang_confidence/s.paths,'Wang',WANG)
        level(a,'Reports available (%)')
        a.set_ylim(0,107)
        legend(a,'lower left',2)
    export(fig,out,'confidence')


def images(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        a = panel(fig,i,0,'Image ranks')
        f = table(src,'images_ranks',task)
        for j,(name,c) in enumerate([('raw',GRAY),('centered',TEAL)]):
            u = f[f.analysis==name].set_index('endpoint').loc[KEYS]
            a.errorbar(np.arange(3)+.21*(j-.5),u.spearman,yerr=intervals(u,'spearman'),
                       fmt='o',ms=4,lw=.8,capsize=3,capthick=.8,color=c,
                       label=['Raw','Within condition'][j])
        a.set(xticks=range(3),xticklabels=SHORT,xlim=(-.5,2.5),ylabel='Spearman r',ylim=(-.21,.74))
        rule(a)
        legend(a,'upper left',2)
        g = table(src,'images_choices',task)
        g = g[(g.category=='all')&(g.replacement_pct!='all')]
        a = panel(fig,i,1,'Most frequent outcome')
        series(a,g.human_top_pct,'Human',HUMAN)
        series(a,g.wang_top_pct,'Wang',WANG)
        level(a,'Mean top share (%)')
        a.set_ylim(20,105)
        legend(a,'lower left',2)
        a = panel(fig,i,2,'Choice probabilities')
        series(a,g.human_others_brier,'Other people',HUMAN)
        series(a,g.wang_brier,'Wang',WANG)
        a.axhline(g.uniform_brier.iloc[0],color=RUST,lw=.9,ls='--',label='Uniform')
        level(a,'Mean Brier score')
        a.set_ylim(0,1.77)
        legend(a,'upper left',3)
    export(fig,out,'images')


def persons(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = table(src,'participants_images',task)
        order = ['accuracy','departure','confidence']
        for j,mode in enumerate(['marginal','condition_centered']):
            a = panel(fig,i,j,['Image ranks','Within-condition ranks'][j])
            g = f[f.analysis==mode].set_index('metric').loc[order]
            groups(a,SHORT,[g.lopo_rho,g.wang_rho],COLORS,['Other 19','Wang'])
            a.set(ylabel='Mean Spearman r',ylim=(0,1.23*max(g.wang_rho.max(),g.lopo_rho.max())+.05))
            legend(a,'upper left',2)
        a = panel(fig,i,2,'Closer condition profile')
        f = table(src,'participants_profiles',task)
        g = f[(f.support=='available')&(f.analysis=='centered')].set_index('metric').loc[order]
        groups(a,SHORT,[g.lopo_lower_count,g.wang_lower_count],COLORS,['Other 19','Wang'])
        a.set(ylabel='Observers',ylim=(0,22),yticks=[0,5,10,15,20])
        legend(a,'upper left',2)
    export(fig,out,'participants')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for draw in (profiles,condition_grid,diagnostics,choices,timing,confidence,images,persons):
        draw(args.source,args.out)
