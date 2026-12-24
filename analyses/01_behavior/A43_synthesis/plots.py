"""Five synthesis figures with editable labels at 173.8 by 164 mm."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'05_neural'))
from A41_origins.plots import (mpl, TASKS, LEVELS, BLUE, RUST, TEAL, SUB, GRAY, INK,
                               sheet, export, points, legend, panel, data, base)

mpl.rcParams['svg.hashsalt'] = 'r10-synthesis'
METRICS = ['accuracy_pct','departure_ms','confidence']
LABELS = ['Accuracy','Departure','Confidence']
COLORS = [BLUE,TEAL]


def behavior(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'profiles',t)
        for j,m in enumerate(METRICS):
            a = panel(fig,i,j,LABELS[j])
            v = d[d.metric==m].sort_values('replacement_pct')
            for l,k in enumerate(['human','wang']):
                points(a,LEVELS,v[k],COLORS[l],'os'[l],ls=['-','--'][l])
            a.set(xticks=LEVELS,ylim=[(38,100),(430,825),(40,90)][j],
                  ylabel=['Correct (%)','Time (ms)','Score (0–100)'][j])
            if j==2:
                a.set_xlabel('Foreground replacement (%)')
    legend(fig,['Human','Wang'],COLORS,51)
    export(fig,out,'behavior')


def grouped(a,labels,pairs,limits,title,decimals=1):
    x = np.arange(len(labels))
    bottom,top = limits
    for j,values in enumerate(np.array(pairs).T):
        loc = x+.34*(j-.5)
        a.bar(loc,values,.31,color=COLORS[j])
        for u,v in zip(loc,values):
            a.annotate(f'{v:.{decimals}f}',(u,v),xytext=(0,2 if v>=0 else -2),
                       textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=8)
    a.set(xticks=x,xticklabels=labels,ylim=(bottom,top),ylabel=title,xlim=(-.55,len(labels)-.45))
    if bottom<0:
        base(a)


def stages(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        s = data(src,'signals',t).set_index('measure')
        a = panel(fig,i,0,'Conv3 activity by bin five')
        grouped(a,['All sites','Selected sites'],s.loc[['all_conv3_bin5','selected_conv3_bin5'],
                ['mean68','mean92']],(0,72),'Active sites (%)')
        b = panel(fig,i,1,'Input over the first 35 ms')
        grouped(b,['Total','Target − rival'],s.loc[['input_total','input_margin'],['mean68','mean92']],
                (-2.4,10),'Expected events',2)
        c = panel(fig,i,2,'Pool activity at 101.7 ms')
        v = s.loc['wang_margin']
        vals = [v.mean68,v.mean92]
        c.bar([0,1],vals,.56,color=COLORS)
        for j,z in enumerate(vals):
            c.annotate(f'{z:+.2f}',(j,z),xytext=(0,2 if z>=0 else -2),textcoords='offset points',
                       ha='center',va='bottom' if z>=0 else 'top',fontsize=8)
        c.set(xticks=[0,1],xticklabels=['68%','92%'],ylim=(-11,16),
              ylabel='Target − rival (pp)',xlabel='Foreground replacement')
        base(c)
    legend(fig,['68% replacement','92% replacement'],COLORS,51,bars=True)
    export(fig,out,'stages')


def formation(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'decision_account',t).iloc[0]
        q = data(src,'endpoints',t).set_index('metric').loc['departure_ms']
        a = panel(fig,i,0,'Input leader matches choice')
        b = panel(fig,i,1,'Evidence on wrong decisions')
        c = panel(fig,i,2,'Slowing from 68% to 92%')
        for ax,lab,vals,col,lim,ylab in [
            (a,['101.7 ms','Decision'],[d.early_input_match_pct,d.crossing_input_match_pct],
             [GRAY,TEAL],114,'Resolved paths (%)'),
            (b,['Rival in all three','Target count lead*'],[d.three_way_pct,d.split_pct],
             [RUST,BLUE],103,'Wrong decisions (%)'),
            (c,['Human','Wang','Rate wait','Gap wait'],[q.human_change,q.wang_change,
             d.rate_change_ms,d.gap_change_ms],[BLUE,TEAL,GRAY,RUST],212,'Change (ms)')]:
            ax.bar(range(len(lab)),vals,.59,color=col)
            ax.set(xticks=range(len(lab)),xticklabels=lab,ylim=(0,lim),ylabel=ylab)
            for j,u in enumerate(vals):
                ax.annotate(f'{u:.2f}',(j,u),xytext=(0,2),textcoords='offset points',ha='center',fontsize=8)
    export(fig,out,'formation')


def resolution(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        e = data(src,'endpoints',t).set_index('metric').loc[METRICS]
        d = data(src,'decision_account',t).iloc[0]
        widths = data(src,'distributions',t).set_index('metric')
        a = panel(fig,i,0,'Agreement by level')
        for j,row in enumerate(e.itertuples()):
            a.plot([j-.12,j+.12],[row.condition_rho,row.centered_image_rho],color=GRAY,lw=.8)
            a.scatter(j-.12,row.condition_rho,marker='o',s=15,color=BLUE,zorder=3)
            a.errorbar(j+.12,row.centered_image_rho,yerr=[[row.centered_image_rho-row.centered_image_lo],
                       [row.centered_image_hi-row.centered_image_rho]],fmt='s',ms=3.4,capsize=2,color=RUST)
        base(a)
        a.set(xticks=range(3),xticklabels=LABELS,ylabel='Spearman correlation',ylim=(-.22,1.04),xlim=(-.42,2.42))
        b = panel(fig,i,1,'Departure spread')
        grouped(b,['Correct','Wrong'],widths.loc[['width_correct_ms','width_error_ms'],['human','wang']],
                (0,1100),'P90 − P10 (ms)',0)
        c = panel(fig,i,2,'Reported confidence')
        grouped(c,['Correct','Wrong'],[[d.human_correct_confidence,d.wang_correct_confidence],
               [d.human_error_confidence,d.wang_error_confidence]],(0,100),'Score (0–100)')
    from matplotlib.lines import Line2D
    fig.legend([Line2D([],[],marker=r,ls='none',color=k,ms=3.8) for r,k in [('o',BLUE),('s',RUST)]],
               ['Condition means','Images after condition centering'],loc='center',ncol=2,
               frameon=False,bbox_to_anchor=(.5,1-51/164),handletextpad=.1)
    legend(fig,['Human','Wang'],COLORS,105,bars=True)
    export(fig,out,'resolution')


def intervals(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        z = data(src,'endpoints',t).set_index('metric')
        for j,m in enumerate(METRICS):
            d = z.loc[m]
            v = d.change_gap
            a = panel(fig,i,j,LABELS[j]+' change')
            a.grid(False)
            a.axvline(0,ls='--',lw=.8,color=SUB)
            for l,f in enumerate(['fixed','crossed']):
                low,high = d[f+'_lo'],d[f+'_hi']
                a.errorbar(v,1-l,xerr=[[v-low],[high-v]],color=COLORS[l],fmt='os'[l],ms=3.5,capsize=2)
                a.text(v,1-l+.17,f'{v:+.1f}  [{low:+.1f}, {high:+.1f}]',ha='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.6))
            a.set(yticks=[0,1],yticklabels=['Joint','Fixed'],ylim=(-.5,1.64),
                  xlim=[(-25,25),(-255,115),(-17,37)][j],
                  xlabel='Wang − human ('+['pp','ms','points'][j]+')')
    export(fig,out,'intervals')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for draw in [behavior,stages,formation,resolution,intervals]:
        draw(args.source,args.out)
