"""A41 charts from public aggregates. Each sheet is 173.8 by 164 mm."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from A38_transfer.plots import (mpl, TASKS, NAMES, CATS, LEVELS, SUB, BLUE, RUST, TEAL,
                                GRAY, INK, axis, sheet, export, matrix, points)

mpl.rcParams['svg.hashsalt'] = 'origins-r10'
PALETTE = [BLUE,TEAL,RUST,GRAY]


def legend(fig,labels,colors,y,bars=False,plain=False):
    handles = [Patch(facecolor=c) if bars else Line2D([],[],lw=1.05,color=c,
               marker=None if plain else 'os^D'[j],ms=3.3,ls=['-','--','-.',':'][j])
               for j,c in enumerate(colors)]
    fig.legend(handles,labels,loc='center',ncol=len(labels),frameon=False,
               bbox_to_anchor=(.5,1-y/164),handlelength=2.2,handletextpad=.5,columnspacing=1.6)


def data(src,name,task):
    frame = pd.read_csv(src/(name+'.csv'),dtype={'replacement_pct':str})
    return frame[frame.task==task].reset_index(drop=True)


def panel(fig,i,r,label):
    return axis(fig,i,11+54*r,'ABCDEF'[2*r+i],NAMES[i]+'   /   '+label,30)


def levels(d):
    if 'category' in d:
        d = d[d.category=='all']
    return d.set_index('replacement_pct').loc[list(map(str,LEVELS))]


def overall(d):
    return d[(d.category=='all')&(d.replacement_pct=='all')]


def bars(a,labels,values,colors=PALETTE,decimals=None):
    x = np.arange(len(labels))
    a.bar(x,values,.62,color=list(colors))
    a.set_xticks(x,labels)
    if decimals is not None:
        for j,v in enumerate(values):
            a.annotate(f'{v:.{decimals}f}',(j,v),xytext=(0,2),textcoords='offset points',
                       fontsize=8,ha='center')


def curves(a,x,values,colors=PALETTE):
    for j,v in enumerate(values):
        points(a,x,v,colors[j],'os^D'[j],ls=['-','--','-.',':'][j])
    a.set_xticks(x)


def base(a):
    a.axhline(0,lw=.6,ls='--',color=SUB,zorder=1)


def routes(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        z = overall(data(src,'checkpoints',t)).query('outcome=="error"')
        a = panel(fig,i,0,'Who led on errors?')
        curves(a,[0,1,2],[100*z[k+'_chosen']/z.paths for k in ['count','input','pool','all']])
        a.set(xticklabels=['90.7 ms','101.7 ms','Decision'],ylabel='Chosen rival leads (%)',ylim=(0,105))
        a = panel(fig,i,1,'Agreement at decision')
        z = overall(data(src,'origins_summary',t)).iloc[0]
        v = [100*z[k]/z.errors for k in ['all_match','from_input','from_pool','native_only']]
        bars(a,['All three','Input + pool','Pool','Readout'],v,decimals=1)
        a.set(ylabel='Wrong decisions (%)',ylim=(0,104))
        a = panel(fig,i,2,'Window sensitivity')
        w = overall(data(src,'window_check',t))
        for j,name in enumerate(['error','correct']):
            z = w[w.outcome==name]
            points(a,range(5),100*z.all_match/z.paths,[RUST,TEAL][j],'os'[j],ls=['-','--'][j])
        a.set(xticks=range(5),xticklabels=z.window_ms.astype(int),ylabel='All three agree (%)',
              ylim=(30,103))
    legend(fig,['Conv3 counts','Integrated input','50 ms pool','All three together'],PALETTE,y=51)
    legend(fig,['Errors','Correct decisions'],[RUST,TEAL],y=159)
    export(fig,out,'routes')


def histories(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        m = data(src,'followup',t)
        a = panel(fig,i,0,'Input after decision')
        b = panel(fig,i,1,'Activity after decision')
        c = panel(fig,i,2,'Same images only')
        for j,g in enumerate(['count_target','count_chosen']):
            f = m[m.group==g]
            for ax,y in [(a,100*f.new_target/f.paths),(b,100*f.pool_target/f.paths),
                         (c,f.common_target_pct)]:
                if ax==a:
                    y = y.where(f.lag_ms>0)
                ax.plot(f.lag_ms,y,color=[TEAL,RUST][j],ls=['-','--'][j],lw=1.1)
                ax.set(xticks=range(0,101,20),ylim=(-2,104),xlim=(-2,102),ylabel='Target leads (%)')
        c.set_xlabel('Time since decision (ms)')
    legend(fig,['Conv3 counts favor target','Conv3 counts favor chosen rival'],[TEAL,RUST],y=51,plain=True)
    export(fig,out,'histories')


def alternatives(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        z = data(src,'rivals',t)
        cats = CATS[i]
        for r,(key,title,scale) in enumerate([('errors','Wrong choices',410),
                ('all_match','All three agree',410),
                ('count_target_input_chosen','Target count, rival input',110)]):
            a = panel(fig,i,r,title)
            grid = z.groupby(['category','rival'])[key].sum().unstack().reindex(index=cats,columns=cats)
            matrix(a,grid.to_numpy(),cats,cats,scale,dec=0)
            if r==2:
                a.set_xlabel('Chosen rival')
    export(fig,out,'alternatives')


def cells(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        z = data(src,'integrated_cells',t)
        for r,(key,title,scale) in enumerate([('errors','Wrong decisions',190),
                ('timeouts','No decision',110),('accuracy_pct_gap','Accuracy gap (pp)',19)]):
            a = panel(fig,i,r,title)
            grid = z.pivot(index='category',columns='replacement_pct',values=key)
            matrix(a,grid.loc[CATS[i],list(map(str,LEVELS))].to_numpy(),LEVELS,CATS[i],scale,int(r==2))
            if r==2:
                a.set_xlabel('Replacement (%)')
    export(fig,out,'conditions')


def accuracy(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'target_distances',t).set_index('stage')
        labs = ['Counts','Full','Kept','Stop','50 ms','Native','Final']
        stages = ['final_counts','full_input','covered_input','stopped_input','pool50','native','wang']
        a = panel(fig,i,0,'Distance to human accuracy')
        v = d.loc[stages].mae_pp
        bars(a,labs,v,[GRAY,BLUE,BLUE,BLUE,TEAL,TEAL,RUST],1)
        a.set(ylabel='Absolute gap (pp)',ylim=(0,[25,62][i]))
        m = levels(data(src,'human_balance',t))
        b = panel(fig,i,1,'Accuracy components')
        curves(b,LEVELS,[m.correct_against_error,-m.rival_loss,-m.timeout_loss])
        base(b)
        b.set(ylabel='Contribution (pp)',ylim=(-25,32))
        c = panel(fig,i,2,'Net accuracy difference')
        bars(c,LEVELS,m.gap_pp,[BLUE if v>=0 else RUST for v in m.gap_pp])
        base(c)
        c.set(ylabel='Wang − human (pp)',ylim=(-5,8),xlabel='Replacement (%)')
    legend(fig,['Correct vs human error','Rival vs human target','Timeout vs human target'],PALETTE[:3],y=105)
    export(fig,out,'balance')


def distribution(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        m = data(src,'scores_stages',t).query('cutoff=="crossing"')
        q = overall(m)
        a = panel(fig,i,0,'Human choice distribution')
        base_score = q.uniform_brier.iloc[0]
        a.axhline(base_score,color=SUB,lw=.75,ls='--')
        a.errorbar(range(5),q.brier,yerr=[q.brier-q.lower95,q.upper95-q.brier],fmt='o',
                   color=BLUE,ms=3.6,capsize=2,lw=1)
        a.set(xticks=range(5),xticklabels=['Counts','Softmax','Input','50 ms','Choice'],
              ylabel='Brier score',ylim=(.28,1.18),xlim=(-.48,4.48))
        r = data(src,'scores_readout',t)
        b = panel(fig,i,1,'Change in Brier score')
        v = levels(r[r.earlier=='pools'])
        h = levels(r[r.earlier=='native'])
        curves(b,LEVELS,[v.delta_brier,h.delta_brier],[TEAL,RUST])
        base(b)
        b.set(ylabel='Later − earlier',ylim=(-.07,.38))
        c = panel(fig,i,2,'Native window to choices')
        curves(c,LEVELS,[h.delta_concentration,h.delta_alignment])
        c.set(ylabel='Score component',ylim=(-.07,.51))
        base(c)
    legend(fig,['50 ms to native window','Native window to choices'],[TEAL,RUST],y=105)
    legend(fig,['Change in concentration','Change in alignment'],[BLUE,TEAL],y=159)
    export(fig,out,'distribution')


def timing(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = levels(data(src,'timeparts_summary',t))
        a = panel(fig,i,0,'Departure time')
        curves(a,LEVELS,[d.human_ms,d.wang_ms,d.floor_ms])
        a.set(ylabel='Time (ms)',ylim=(370,850))
        b = panel(fig,i,1,'Absolute departure gap')
        bottom = np.zeros(5)
        for j,key in enumerate(['minimum_mae_ms','excess_late_ms','early_ms']):
            y = d[key].to_numpy()
            b.bar(LEVELS,y,width=3.5,bottom=bottom,color=[GRAY,RUST,TEAL][j])
            bottom += y
        b.set(ylabel='Mean error (ms)',xticks=LEVELS,ylim=(0,76))
        c = panel(fig,i,2,'Image weighting')
        curves(c,LEVELS,[d.gap_ms,d.matched_gap_ms,d.complete_gap_ms])
        base(c)
        c.set(ylabel='Wang − human (ms)',ylim=(-100,75))
    legend(fig,['Human','Wang','Minimum departure'],PALETTE[:3],y=51)
    legend(fig,['Minimum above human','Additional lateness','Early departure'],[GRAY,RUST,TEAL],y=105,bars=True)
    legend(fig,['Pooled','Shared images','All ten resolved'],PALETTE[:3],y=159)
    export(fig,out,'timing')


def confidence(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        m = levels(data(src,'confidence_summary',t).query('screen=="C1"'))
        a = panel(fig,i,0,'Confidence gap')
        a.errorbar(LEVELS,m.gap,yerr=[m.gap-m.gap_lo95,m.gap_hi95-m.gap],fmt='o-',
                   color=BLUE,ms=3.4,capsize=2,lw=1)
        a.set(ylabel='Wang − human (points)',xticks=LEVELS)
        base(a)
        b = panel(fig,i,1,'Components of the gap')
        curves(b,LEVELS,[m.mixture,m.correct_scores,m.error_scores])
        b.set(ylabel='Contribution (points)',ylim=(-5,12))
        base(b)
        c = panel(fig,i,2,'Errors with confidence ≥80')
        q = overall(data(src,'confidence_paths',t)).query('screen=="C1" and group=="high80_error"').iloc[0]
        v = [100*q.input_choice_chosen/q.paths,100*q.new_input_target/q.paths,
             100*q.target_plus100/q.paths,q.human_target_pct]
        bars(c,['Rival input','New target','Pool +100','Human'],v,[RUST,BLUE,TEAL,GRAY],1)
        c.set(ylabel='Proportion (%)',ylim=(0,119))
    legend(fig,['Outcome mix','Scores on correct choices','Scores on errors'],PALETTE[:3],y=105)
    export(fig,out,'confidence')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for draw in [routes,histories,alternatives,cells,accuracy,distribution,timing,confidence]:
        draw(args.source,args.out)
