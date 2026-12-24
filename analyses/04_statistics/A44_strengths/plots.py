"""A44 figures, native size 173.8 x 164 mm. Aggregate data only."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'05_neural'))
from A41_origins.plots import (mpl, TASKS, LEVELS, BLUE, RUST, TEAL, GRAY, INK, SUB,
                               sheet, export, points, legend, panel, base)
from A38_transfer.plots import CATS, LinearSegmentedColormap, Rectangle

mpl.rcParams['svg.hashsalt'] = 'R10strengths'
LABELS = ['Accuracy','Departure','Confidence']
MEASURES = ['accuracy_pct','departure_ms','confidence']
COLORS = [BLUE,TEAL,RUST]


def data(src,stem,task):
    d = pd.read_csv(src/(stem+'.csv'))
    return d[d.task==task].reset_index(drop=True)


def levels(a):
    a.set(xticks=LEVELS,xlim=(66.3,93.7))


def line(a, values, j, colors=COLORS):
    points(a,LEVELS,values,colors[j],'os^'[j],ls=['-','--','-.'][j])
    levels(a)


def estimate(a,x,y,lo,hi,color,marker='o',fill=True):
    a.vlines(x,lo,hi,color=color,lw=.95,zorder=3)
    a.plot([x,x],[lo,hi],ls='none',marker='_',ms=5,color=color,mew=.9)
    a.plot(x,y,marker,ms=4.3,color=color,mfc=color if fill else 'white',mew=1,zorder=5)


def primary(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        rows = data(src,'primary',t).set_index('metric')
        specs = [('brier','Choice error','Brier',(-.042,.104),3),
                 ('slowing_ms','Slowing error','ms',(-40,85),1),
                 ('width_ms','Spread error','ms',(-40,85),1)]
        for j,(name,title,unit,limits,dec) in enumerate(specs):
            a = panel(fig,i,j,title)
            r = rows.loc[name]
            v = r.advantage
            a.grid(False)
            a.axvline(0,color=SUB,ls='--',lw=.75)
            for y,(low,high,c,marker) in enumerate([(r.bonf_low,r.bonf_high,TEAL,'s'),
                                                     (r.low95,r.high95,BLUE,'o')]):
                a.hlines(y,low,high,lw=1.15,color=c)
                a.plot([low,high],[y,y],ls='',marker='|',color=c,mew=.9,ms=5)
                a.plot(v,y,marker,ms=4.1,color=c)
                label = f'{v:+.{dec}f}   [{low:+.{dec}f}, {high:+.{dec}f}]'.replace('-','−')
                a.text(.51,y+.19,label,transform=a.get_yaxis_transform(),ha='center',
                       color=c,fontsize=8,bbox=dict(facecolor='white',pad=.3,edgecolor='none'))
            a.set(yticks=[0,1],yticklabels=['Adj.','95%'],ylim=(-.34,1.57),
                  xlim=limits,xlabel=f'Accumulator − Wang ({unit})')
            if j==0:
                a.set_xticks([-.04,0,.04,.08])
            else:
                a.set_xticks([-40,-20,0,20,40,60,80])
    export(fig,out,'primary_effects')


def choices(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'posthoc',t).sort_values('replacement_pct')
        a = panel(fig,i,0,'Choice loss')
        line(a,d.wang,0,[TEAL,RUST])
        line(a,d.accumulator,1,[TEAL,RUST])
        a.axhline(1-1/(i+3),c=SUB,ls=':',lw=1)
        a.set(ylabel='Brier score',ylim=(.1,1.42))
        a = panel(fig,i,1,'Paired differences')
        base(a)
        for r in d.itertuples():
            estimate(a,r.replacement_pct,r.advantage,r.low95,r.high95,BLUE,
                     fill=r.passes_both)
        levels(a)
        a.set(ylabel='Brier difference',ylim=(-.022,.131))
        a.set_xlabel('Foreground replacement (%)',labelpad=1)
        a = panel(fig,i,2,'Source of the difference')
        c = data(src,'choice_detail',t)
        c = c[c.subset.isin([str(x) for x in LEVELS])]
        base(a)
        for j,(col,color) in enumerate([('concentration_term',BLUE),('agreement_term',RUST)]):
            a.bar(np.array(LEVELS)+(2*j-1)*1.05,c[col],1.94,color=color)
        a.set(xticks=LEVELS,xlim=(64.7,95.3),ylabel='Brier contribution',ylim=(-.03,.105))
    legend(fig,['Wang','Accumulator'],[TEAL,RUST],51)
    legend(fig,['Concentration','Probability on human choice'],[BLUE,RUST],159,bars=True)
    export(fig,out,'choice_patterns')


def conditions(src,out):
    fig = sheet(164)
    cmap = LinearSegmentedColormap.from_list('diff',[RUST,'#FAFBFC',TEAL])
    for i,t in enumerate(TASKS):
        d = data(src,'cells',t)
        a = panel(fig,i,0,'Brier difference')
        z = d.pivot(index='category',columns='replacement_pct',values='advantage').loc[CATS[i]]
        a.grid(False)
        for u, row in enumerate(z.values):
            for j,val in enumerate(row):
                a.add_patch(Rectangle((j-.5,u-.5),1,1,color=cmap((val+.15)/.30),lw=0))
                label = f'{val:+.3f}'.replace('-','−') if abs(val)>.0005 else '0'
                a.text(j,u,label,ha='center',va='center',fontsize=8,
                       color='white' if abs(val)>.091 else INK)
        a.set(xlim=(-.5,4.5),ylim=(len(z)-.5,-.5),xticks=range(5),xticklabels=LEVELS,yticks=range(len(z)),yticklabels=CATS[i])
        for edge in a.spines.values():
            edge.set_visible(False)
        a.tick_params(length=0)
        m = d.groupby('replacement_pct').mean(numeric_only=True)
        a = panel(fig,i,1,'Departure time')
        for j,name in enumerate(['human','wang','accumulator']):
            line(a,m[name+'_time_ms'],j)
        a.set(ylim=(415,830),ylabel='Time (ms)')
        a = panel(fig,i,2,'Unresolved paths')
        for j,name in enumerate(['wang','accumulator']):
            line(a,m[name+'_timeouts']/3.6,j+1)
        a.set(ylabel='Timeouts (%)',ylim=(-1,26),xlabel='Foreground replacement (%)')
    legend(fig,['Human','Wang','Accumulator'],COLORS,104.5)
    # Use the same shapes as the row above. The human series has no circuit timeouts.
    export(fig,out,'condition_grid')


def neural(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        trace = data(src,'neural_trace',t)
        m = data(src,'neural',t).set_index('contrast')
        for j,(name,title) in enumerate([('choice','Different choices'),('timing','Same choice')]):
            a = panel(fig,i,j,title)
            z = trace[trace.contrast==name]
            a.axhline(50,c=SUB,ls='--',lw=.75)
            a.fill_between(z.time_ms,z.lower95,z.upper95,color=COLORS[j],alpha=.14)
            a.plot(z.time_ms,z.concordance_pct,c=COLORS[j],lw=1.1)
            a.set(xticks=[66.7,76.7,86.7,96.7,101.7],xlim=(65.7,103.4),ylim=(41,81) if j==0 else (44,65),
                  ylabel='Concordance (%)')
            if j:
                a.set_xlabel('Circuit time (ms)',labelpad=1)
        a = panel(fig,i,2,'Change from onset')
        base(a)
        for j,name in enumerate(['choice','timing']):
            r = m.loc[name]
            for f,prefix in enumerate(['repeats_','']):
                estimate(a,j+(.12 if f else -.12),r.change_pp,r[prefix+'change_lower95'],
                         r[prefix+'change_upper95'],[GRAY,TEAL][f],'os'[f])
        a.set(xticks=[0,1],xticklabels=['Choice','Timing'],ylabel='Change (pp)',
              ylim=(-6,25),xlim=(-.5,1.5))
    legend(fig,['Repeats only','Objects and repeats'],[GRAY,TEAL],159)
    export(fig,out,'competition')


def behavior(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'behavior_benchmark',t).set_index('metric').loc[MEASURES]
        a = panel(fig,i,0,'Condition profiles')
        base(a)
        for j,col in enumerate(['raw_r','level_removed_r','interaction_r']):
            for l,(_,r) in enumerate(d.iterrows()):
                estimate(a,l+(j-1)*.21,r[col],r[col+'_lo95'],r[col+'_hi95'],COLORS[j],'os^'[j])
        a.set(xticks=range(3),xticklabels=LABELS,ylim=(-1.05,1.12),xlim=(-.5,2.5),ylabel='Pearson r')
        q = data(src,'behavior_profiles',t)
        for l,(key,label,units,bounds) in enumerate([('departure_ms','Individual timing','ms',(-25,40)),
                                                   ('confidence','Individual confidence','points',(-5.3,3.3))]):
            a = panel(fig,i,l+1,label)
            base(a)
            d = q[q.metric==key].set_index('profile')
            for j,kind in enumerate(['raw','centered']):
                r = d.loc[kind]
                estimate(a,j,r.mae_gain,r.crossed_lo95,r.crossed_hi95,BLUE)
                a.annotate(f'{r.mae_gain:+.2f}'.replace('-','−'),(j,r.mae_gain),
                           xytext=(6,0),textcoords='offset points',va='center',fontsize=8,bbox=dict(facecolor="white",edgecolor="none",pad=.1))
            a.set(xticks=[0,1],xticklabels=['Original','Mean removed'],xlim=(-.51,1.55),
                  ylabel='Peer − Wang ('+units+')',ylim=bounds)
    legend(fig,['Original','Level mean removed','Both means removed'],COLORS,51)
    export(fig,out,'comparators')


def predict(src,out):
    fig = sheet(164)
    for i,t in enumerate(TASKS):
        d = data(src,'predict_summary',t)
        for j,(spec,label,limits) in enumerate([
            ('upstream','Visual features and input',(-12,25)),('full','All early features',(-12,25)),
            ('wang_increment','Added Wang activity',(-2.5,1.9))]):
            a = panel(fig,i,j,label)
            base(a)
            q = d[d.contrast==spec].set_index('endpoint').loc[MEASURES]
            for l,r in enumerate(q.itertuples()):
                estimate(a,l,r.gain_pct,r.lo95,r.hi95,COLORS[j])
                text = f'{r.gain_pct:+.2f}'.replace('-','−')
                a.annotate(text,(l,r.gain_pct),xytext=(5,0),textcoords='offset points',
                           color=INK,fontsize=8,va='center',
                           bbox=dict(facecolor='white',edgecolor='none',pad=.35))
            a.set(xticks=range(3),xticklabels=LABELS,xlim=(-.41,2.65),ylim=limits,
                  ylabel='MSE gain (%)')
    export(fig,out,'prediction')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for draw in [primary,choices,conditions,neural,behavior,predict]:
        draw(args.source,args.out)
