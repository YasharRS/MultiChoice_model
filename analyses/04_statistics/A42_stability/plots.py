"""Render ten vector figures at their final width of 173.8 mm."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'05_neural'))
from A41_origins.plots import (mpl, TASKS, CATS, LEVELS, BLUE, RUST, TEAL, SUB, GRAY, INK,
                               sheet, export, matrix, points, legend, panel, data, overall, base)

mpl.rcParams['svg.hashsalt'] = 'stability-r10'
METRICS = ['accuracy_pct','departure_ms','confidence']
TITLES = ['Accuracy','Departure','Confidence']
UNITS = ['pp','ms','points']
COLORS = [BLUE,TEAL,RUST]


def frame(d,i,key):
    a = d.pivot(index='category',columns='replacement_pct',values=key)
    return a.loc[CATS[i],list(map(str,LEVELS))].to_numpy()


def repeat_range(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        q = data(src,'repeats_summary',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,TITLES[j]+' error')
            d = q[q.metric==m].sort_values('repeats')
            a.fill_between(d.repeats,d.mae_min,d.mae_max,color='#C9DFE9')
            for col in ['mae_min','mae_max']:
                a.plot(d.repeats,d[col],color=GRAY,lw=.65)
            points(a,d.repeats,d.mae_mean,COLORS[j])
            a.set(ylabel='MAE ('+UNITS[j]+')',xticks=range(1,11),xlabel='Repeats retained')
            a.ticklabel_format(axis='y',useOffset=False)
            a.margins(y=.12)
    export(fig,out,'repeat_range')


def sampling(src,out):
    fig = sheet(164)
    names = ['people','repeats','objects','people_repeats','crossed']
    labels = ['People','Runs','Objects','P + R','All']
    for i,t in enumerate(TASKS):
        z = data(src,'sampling_summary',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,TITLES[j]+' error')
            d = z[z.metric==m].set_index('scheme').loc[names]
            a.axhline(1,color=RUST,ls='--',lw=.9)
            a.axhline(d.mae.iloc[0]/d.margin.iloc[0],color=SUB,ls=':',lw=.85)
            a.errorbar(range(5),d.mae_median/d.margin,yerr=[(d.mae_median-d.mae_lo95)/d.margin,
                (d.mae_hi95-d.mae_median)/d.margin],fmt='o',color=BLUE,ms=3.6,lw=1,capsize=2.5)
            a.set(xticks=range(5),xticklabels=labels,xlim=(-.5,4.5),
                  ylabel='MAE / reference',ylim=(0,[1.8,1.15,1.55][j]))
    export(fig,out,'sampling')


def sign_map(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'stability_cells',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,TITLES[j]+' sign retained (%)')
            z = frame(d,i,m+'_crossed_same_sign_pct')
            matrix(a,z,LEVELS,CATS[i],100,1)
            if j==2:
                a.set_xlabel('Replacement (%)')
    export(fig,out,'sign_map')


def visual(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        a = panel(fig,i,0,'Largest single-site change (pp)')
        d = data(src,'stability_cells',t)
        matrix(a,frame(d,i,'max_site_change_pp'),LEVELS,CATS[i],11,1)
        a.set_xlabel('Replacement (%)')
        z = overall(data(src,'visual_sweep',t)).query('horizon=="crossing"')
        b = panel(fig,i,1,'Allocation sharpness')
        c = panel(fig,i,2,'Later input delivery')
        for ax,param,lab in [(b,'sharpness','Sharpness multiplier'),(c,'delay_ms','Added delay (ms)')]:
            u = z[z.parameter.isin(['baseline',param])].copy()
            if param=='delay_ms':
                u.loc[u.parameter=='baseline','value'] = 0
            u = u.sort_values('value')
            points(ax,u.value,u.match_pct,TEAL)
            ax.scatter(u.loc[u.parameter=='baseline','value'],u.loc[u.parameter=='baseline','match_pct'],
                       s=17,c=RUST,zorder=4,marker='s')
            ax.set(xlabel=lab,ylabel='Input matches (%)')
        b.set(xticks=[.8,.9,1,1.1,1.2],ylim=(96.8,99.1))
        c.set(xticks=[0,5,10,16.7],ylim=([60,101] if i==0 else [94.5,100]))
    export(fig,out,'visual')


def readout(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        q = data(src,'readout_summary',t)
        d = q.query('scope=="local" and family!="confidence"')
        labs = ['W−','W+','R−','R+','G−','G+']+(['T−','T+','D+'] if i==0 else ['T+','D−','D+'])
        x = np.arange(9)
        a = panel(fig,i,0,'Changed outcomes')
        bottom = np.zeros(9)
        for key,color in zip(['switched','gained','lost'],COLORS):
            a.bar(x,d[key],.68,bottom=bottom,color=color)
            bottom += d[key].to_numpy()
        a.set(xticks=x,xticklabels=labs,ylabel='Paths',ylim=(0,143),xlim=(-.6,8.6))
        b = panel(fig,i,1,'Mean absolute error')
        b.axhline(1,color=SUB,lw=.75,ls='--')
        for j,m in enumerate(METRICS):
            b.scatter(x,d[m+'_margin_ratio'],s=13,color=COLORS[j],marker='os^'[j])
        b.set(xticks=x,xticklabels=labs,ylabel='MAE / reference',ylim=(.2,1.08),xlim=(-.6,8.6))
        c = panel(fig,i,2,'Repeats meeting each check')
        for j,key in enumerate(['control_pass_repeats','repeats_C1_ge95']):
            c.bar(x+(.18 if j else -.18),d[key],.34,color=[BLUE,TEAL][j])
        c.set(xticks=x,xticklabels=labs,ylim=(0,11),xlim=(-.6,8.6),ylabel='Repeats',yticks=[0,5,10])
    legend(fig,['Different choice','New decision','New timeout'],COLORS,51,bars=True)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([],[],marker='os^'[j],ls='none',color=c,ms=3.6) for j,c in enumerate(COLORS)],
               TITLES,loc='center',ncol=3,frameon=False,bbox_to_anchor=(.5,1-105/164),handletextpad=.15)
    legend(fig,['Control responses','C1 coverage ≥95%'],COLORS[:2],159,bars=True)
    export(fig,out,'readout')


def local_map(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'stability_cells',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,TITLES[j]+' shift ('+UNITS[j]+')')
            matrix(a,frame(d,i,m+'_local_max_shift'),LEVELS,CATS[i],[7,19,8][j],1)
            if j==2:
                a.set_xlabel('Replacement (%)')
    export(fig,out,'local_map')


def selection(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        q = data(src,'readout_support',t)
        name = ['gap+10pct','rate+10pct'][i]
        d = q[(q.name==name)&(q.replacement_pct=='92')&(q.metric=='departure_ms')].set_index('category').loc[CATS[i]]
        a = panel(fig,i,0,['Higher gap at 92%','Higher rate at 92%'][i])
        x = np.arange(len(d))
        for j,col in enumerate(['paired_change','lost_effect','net_shift']):
            a.bar(x+.235*(j-1),d[col],.22,color=COLORS[j])
        base(a)
        a.set(xticks=x,xticklabels=CATS[i],ylabel='Time shift (ms)')
        z = data(src,'readout_summary',t).query('family in ["original","deadline"]').sort_values('deadline_ms')
        for j,(col,title,label) in enumerate([('timeouts','Deadline and coverage','Timeouts'),
                 ('departure_ms_trend_gap','Shortfall in slowing','Wang − human (ms)')],1):
            a = panel(fig,i,j,title)
            points(a,z.deadline_ms,z[col],TEAL)
            u = z[z.name=='original']
            a.scatter(u.deadline_ms,u[col],marker='s',s=17,c=RUST,zorder=4)
            a.set(xticks=z.deadline_ms,xticklabels=[f'{v:.0f}' for v in z.deadline_ms],
                  ylabel=label,xlabel='Deadline (ms, rounded)')
            a.margins(y=.13)
    legend(fig,['Same paths','Loss of responses','Net shift'],COLORS,51,bars=True)
    export(fig,out,'selection')


def mappings(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        z = data(src,'mappings',t)
        for j,(param,key,title,xlabel,ylabel,lim) in enumerate([
            ('offset_ms','mae','Departure offset','Offset change (ms)','MAE (ms)',(20,76)),
            ('slope_pct','mae','Confidence scale','Slope change (%)','MAE (points)',(3,10)),
            ('slope_pct','high_errors','Confident wrong choices','Slope change (%)','Errors scoring ≥80',(0,530))]):
            a = panel(fig,i,j,title)
            d = z[z.parameter==param]
            points(a,d.step,d[key],BLUE)
            a.scatter([0],d.loc[d.step==0,key],s=17,c=RUST,zorder=4,marker='s')
            a.set(xticks=d.step,ylim=lim,xlabel=xlabel,ylabel=ylabel)
    export(fig,out,'mappings')


def histories(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        q = data(src,'readout_summary',t)
        a = panel(fig,i,0,['Decision gate','Required dwell'][i])
        b = panel(fig,i,1,'Shift in input timing')
        d = q[q.family.isin(['original',['gate','dwell'][i]])].sort_values(['gate_ms','dwell_ms'])
        x = d.gate_ms-114.7 if i==0 else d.dwell_ms
        u = overall(data(src,'visual_sweep',t)).query('horizon=="crossing" and parameter in ["baseline","delay_ms"]').copy()
        u.loc[u.parameter=='baseline','value'] = 0
        u = u.sort_values('value')
        for j,(key,v) in enumerate([('all_match_pct','all_three_error_pct'),('split_pct','split_error_pct')]):
            points(a,x,d[key],COLORS[j],'os'[j],ls=['-','--'][j])
            points(b,u.value,u[v],COLORS[j],'os'[j],ls=['-','--'][j])
        a.set(xticks=([-20,-10,0,10,20] if i==0 else [0,5,10,15]),ylabel='Wrong paths (%)',ylim=(-3,100))
        b.set(xticks=[0,5,10,16.7],xlabel='Added delay (ms)',ylabel='Wrong paths (%)',ylim=(-3,100))
        c = panel(fig,i,2,'Agreement across checks')
        z = overall(data(src,'visual_deletions',t)).query('horizon=="crossing" and deletion=="sites"').iloc[0]
        ref = q[q.name=='original'].iloc[0].all_match_pct
        ranges = [(z.min_all_three_error_pct,z.max_all_three_error_pct)]
        for scope in ['local','wide','joint']:
            m = q[q.scope==scope].all_match_pct
            ranges.append((m.min(),m.max()))
        ranges.append((u.all_three_error_pct.min(),u.all_three_error_pct.max()))
        c.axhline(ref,ls='--',color=SUB,lw=.7)
        for j,(lo,hi) in enumerate(ranges):
            c.plot([j,j],[lo,hi],color=[TEAL,BLUE,BLUE,BLUE,RUST][j],lw=1.1,marker='_',ms=7)
        c.set(xticks=range(5),xticklabels=['Sites','Local','Wide','Joint','Delay'],
              ylabel='All three agree (%)',ylim=(30,98),xlim=(-.5,4.5))
    legend(fig,['All three favor rival','Count favors target, input favors rival'],COLORS[:2],51)
    export(fig,out,'histories')


def layers(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        q = data(src,'layer_checks',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,'Human '+TITLES[j].lower())
            d = q[q.outcome==m+'_human'].set_index('predictor').loc[
                ['L1_early_pct','L2_early_pct','L3_early_pct']]
            base(a)
            for l,v in enumerate(['raw','adjusted']):
                x = np.arange(3)+[-.10,.10][l]
                a.vlines(x,d[v+'_min'],d[v+'_max'],color=COLORS[l],lw=1.1)
                a.scatter(x,d[v],s=14,c=COLORS[l],marker='os'[l],zorder=3)
                for key in [v+'_min',v+'_max']:
                    a.scatter(x,d[key],marker='_',s=21,c=COLORS[l],linewidths=1.)
            a.set(xticks=[0,1,2],xticklabels=['Conv1','Conv2','Conv3'],xlim=(-.5,2.5),
                  ylabel='Pearson correlation',ylim=(-1.1,1.1),yticks=[-1,-.5,0,.5,1])
    legend(fig,['Unadjusted','Category and replacement removed'],COLORS[:2],159)
    export(fig,out,'layers')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for draw in [repeat_range,sampling,sign_map,visual,readout,local_map,selection,mappings,histories,layers]:
        draw(args.source,args.out)
