"""Build the seven A39 figures from published aggregates at 173.8 mm width."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from A38_transfer.plots import (mpl, TASKS, NAMES, CATS, LEVELS, SUB,
                                BLUE, RUST, TEAL, GRAY, axis, sheet, export, matrix)

mpl.rcParams['svg.hashsalt'] = 'wang-dynamics-R10'


def data(src, name, task):
    frame = pd.read_csv(src/(name+'.csv'))
    return frame[frame.task==task].reset_index(drop=True)


def lvl(a):
    a.set(xticks=LEVELS,xlim=(66,94),xlabel='Replacement (%)')


def key(a,loc='upper left',**kw):
    a.legend(loc=loc,frameon=False,fontsize=7.6,handlelength=1.55,labelspacing=.24,
             handletextpad=.5,borderaxespad=.15,**kw)


def zero(a,y=0):
    a.axhline(y,color=SUB,lw=.65,ls='--',zorder=1)


def panel(fig,i,r,label):
    return axis(fig,i,11+54*r,'ABCDEF'[2*r+i],NAMES[i]+'   /   '+label,30)


def curve(a,x,y,label,c,dash=False):
    a.plot(x,y,color=c,lw=1.05,ls='--' if dash else '-',label=label)


def full(df):
    return df[df.replacement_pct=='all']


def levels(df):
    return df[df.replacement_pct!='all']


def compare(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = data(src,'onset',task)
        f = f[f.outcome=='all']
        for j,v in enumerate([68,92]):
            g = f[f.replacement_pct==str(v)]
            a = panel(fig,i,j,f'{v}% replacement')
            for col,label,c in [('target_hz','Target',TEAL),('strongest_hz','Strongest rival',RUST),
                                ('mean_rival_hz','Mean rival',BLUE)]:
                curve(a,g.time_ms-66.7,g[col],label,c,col=='mean_rival_hz')
            a.set(xlabel='Time from input onset (ms)',xlim=(0,35),xticks=range(0,36,5),
                  ylabel='Firing rate (Hz)',ylim=(0,[4.1,1.6][j]))
            key(a)
        a = panel(fig,i,2,'Early population shares')
        s = levels(data(src,'summary',task))
        zero(a)
        curve(a,LEVELS,100*s.mean_margin,'Against mean rival',BLUE,True)
        curve(a,LEVELS,100*s.margin,'Against strongest',TEAL)
        a.set(ylabel='Target lead (points)',ylim=(-8,33),yticks=[-5,0,10,20,30])
        key(a,'upper right')
        lvl(a)
    export(fig,out,'competition')


def grid(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        cells = data(src,'wang_cells',task)
        cats = CATS[i]
        cells['early'] = 100*cells.match_early/cells.resolved
        cells['margin_pp'] = cells.margin*100
        cells['timeout_pct'] = 100*cells.timeout/cells.paths
        for j,(col,heading,scale) in enumerate([('margin_pp','Early lead (points)',35),
                ('early','Choice agreement (%)',100),('timeout_pct','Timeouts (%)',35)]):
            a = panel(fig,i,j,heading)
            arr = cells.pivot(index='category',columns='replacement_pct',values=col).loc[cats,LEVELS]
            matrix(a,arr.values,LEVELS,[s.title() for s in cats],scale,1)
            a.set_xlabel('Replacement (%)')
    export(fig,out,'conditions')


def formation(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = full(data(src,'aligned',task))
        f = f[f.relative_ms<=0]
        for j,outcome in enumerate(['correct','error']):
            g = f[f.outcome==outcome]
            a = panel(fig,i,j,['Correct choices','Errors'][j])
            curve(a,g.relative_ms,g.chosen_hz,'Chosen',BLUE)
            curve(a,g.relative_ms,g.strongest_unchosen_hz,'Strongest other',RUST)
            if j:
                curve(a,g.relative_ms,g.target_hz,'Target',TEAL,True)
            a.set(xlabel='Time from choice (ms)',xlim=(-50,0),ylabel='Firing rate (Hz)',
                  ylim=(0,[[12,38],[6.3,27]][j][i]))
            key(a)
        a = panel(fig,i,2,'Chosen pool leads')
        for outcome,label,c in [('correct','Correct',TEAL),('error','Error',RUST)]:
            g = f[f.outcome==outcome]
            curve(a,g.relative_ms,g.choice_leads_pct,label,c,outcome=='error')
        a.set(xlim=(-50,0),xlabel='Time from choice (ms)',ylim=(0,107),ylabel='Resolved paths (%)')
        key(a,'lower right')
    export(fig,out,'formation')


def readout(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        s = levels(data(src,'reader_summary',task))
        g = data(src,'presentation',task)
        a = panel(fig,i,0,'Decisions by time')
        for v,color in [('68',BLUE),('80',TEAL),('92',RUST)]:
            w = g[g.replacement_pct==v]
            a.step(w.time_ms-66.7,100*w.decided/w.paths,where='post',color=color,label=v+'%')
        a.set(xlim=(0,500),ylim=(-3,106),xlabel='Time from input onset (ms)',ylabel='All paths (%)')
        key(a,'lower right')
        a = panel(fig,i,1,'Mean crossing time')
        parts = ([('Gate',114.7,GRAY),('Wait for gap',s.mean_extra_wait_gap_ms,BLUE)] if i==0 else
            [('Gate',50,GRAY),('Wait for rate',s.mean_wait_rate_ms,BLUE),
             ('Gap and retry',s.mean_extra_wait_gap_ms+s.mean_retry_delay_ms,RUST),('Dwell',12,TEAL)])
        base = np.zeros(5)
        for label,val,color in parts:
            a.bar(LEVELS,val,bottom=base,width=3.6,color=color,label=label)
            base += np.asarray(val)
        np.testing.assert_allclose(base,s.mean_crossing_ms)
        a.set(ylabel='Circuit clock (ms)',ylim=(0,[221,345][i]))
        lvl(a)
        key(a,'upper left',ncol=2,columnspacing=1)
        a = panel(fig,i,2,'Unresolved paths')
        if i==0:
            a.bar(LEVELS,100*s.rate_no_gap/s.paths,width=3.6,color=RUST,label='Gap too small')
        else:
            a.bar(LEVELS,100*s.never_rate/s.paths,width=3.6,color=BLUE,label='Rate too low')
            a.bar(LEVELS,100*s.dwell_short/s.paths,bottom=100*s.never_rate/s.paths,width=3.6,
                  color=RUST,label='Dwell too short')
        a.set(ylabel='All paths (%)',ylim=(0,18),yticks=[0,4,8,12,16])
        lvl(a)
        key(a)
    export(fig,out,'readout')


def repeats(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        g = levels(data(src,'repeats_coverage',task))
        g = g[g.category=='all']
        a = panel(fig,i,0,'Choice disagreement')
        a.bar(np.array(LEVELS)-1.05,g.same_image_disagreement_pct,color=TEAL,width=2.1,label='Same image')
        a.bar(np.array(LEVELS)+1.05,g.other_image_disagreement_pct,color=GRAY,width=2.1,label='Different images')
        a.set(ylabel='Resolved pairs (%)',ylim=(0,88),yticks=[0,20,40,60,80],xticks=LEVELS,
              xlabel='Replacement (%)',xlim=(64,96))
        key(a,'upper left',ncol=2,columnspacing=1.2)
        f = data(src,'repeats_trace',task)
        for j,test in enumerate(['choice','timing']):
            g = f[f.contrast==test]
            a = panel(fig,i,j+1,['Different choices','Different times'][j])
            color = [BLUE,TEAL][j]
            zero(a,50)
            a.fill_between(g.time_ms-66.7,g.lower95,g.upper95,color=color,alpha=.16,lw=0)
            curve(a,g.time_ms-66.7,g.concordance_pct,'Pair score',color)
            a.set(xlabel='Time from input onset (ms)',xlim=(0,35),xticks=range(0,36,5),
                  ylabel='Concordance (%)',ylim=[(40,80),(44,65)][j])
    export(fig,out,'repeats')


def post(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = full(data(src,'aligned',task))
        g = f[(f.relative_ms>=0)&(f.outcome=='error')]
        a = panel(fig,i,0,'Activity after an error')
        curve(a,g.relative_ms,g.chosen_hz,'Chosen',RUST)
        curve(a,g.relative_ms,g.target_hz,'Target',TEAL)
        a.set(xlim=(0,100),ylim=(0,[30,56][i]),xlabel='Time after choice (ms)',ylabel='Firing rate (Hz)')
        key(a,'upper left',ncol=2,columnspacing=1)
        a = panel(fig,i,1,'Chosen pool leads')
        for outcome,label,color in [('correct','Correct',TEAL),('error','Error',RUST)]:
            g = f[(f.relative_ms>=0)&(f.outcome==outcome)]
            curve(a,g.relative_ms,g.choice_leads_pct,label,color)
        a.set(xlim=(0,100),ylim=(35,105),xlabel='Time after choice (ms)',ylabel='Resolved paths (%)')
        key(a,'lower left')
        a = panel(fig,i,2,'Target takes the lead')
        e = full(data(src,'error_input',task))
        for j,t in enumerate([50,100]):
            sub = e[e.delay_ms==t]
            for b,favored in enumerate([True,False]):
                group = sub[(sub.input_leader=='target')==favored]
                num,den = group.target_leads.sum(),group.paths.sum()
                val = 100*num/den
                pos = j+(-.205 if favored else .205)
                a.bar(pos,val,width=.375,color=[TEAL,GRAY][b],
                      label=['Target','Other or none'][b] if not j else None)
                a.text(pos,val+2,f'{num}/{den}',ha='center',va='bottom',fontsize=7.5)
        a.set(xticks=[0,1],xticklabels=['50','100'],xlim=(-.54,1.54),ylim=(0,104),
              ylabel='Eligible errors (%)',xlabel='Time after choice (ms)')
        key(a,'upper left',ncol=2,columnspacing=1.3)
    export(fig,out,'postchoice')


def after(src,out):
    fig = sheet(164)
    for i,task in enumerate(TASKS):
        f = full(data(src,'presentation',task))
        a = panel(fig,i,0,'Throughout delivery')
        curve(a,f.time_ms-66.7,f.target_hz,'Target',TEAL)
        curve(a,f.time_ms-66.7,f.strongest_hz,'Strongest rival',RUST)
        a.set(xlim=(0,500),ylim=(0,1.18*max(f.target_hz.max(),f.strongest_hz.max())),
              xlabel='Time from input onset (ms)',ylabel='Firing rate (Hz)')
        key(a,'upper right',ncol=2,columnspacing=1.2)
        a = panel(fig,i,1,'After input offset')
        p = full(data(src,'persistence',task))
        for state,color,label in [('correct',TEAL,'Correct'),('error',RUST,'Error'),('timeout',GRAY,'Timeout')]:
            g = p[p.outcome==state]
            a.plot((g.time_ms-566.7)/1000,g.gap_hz,color=color,marker='o',ms=2.6,label=label)
        a.set(ylabel='Top two gap (Hz)',xlabel='Time from input offset (s)',xlim=(-.04,2.50),
              xticks=[0,.5,1,1.5,2,2.4],ylim=(-1,45))
        key(a,'upper left',ncol=3,columnspacing=.95)
        a = panel(fig,i,2,'Large final gaps')
        g = levels(data(src,'persistence',task))
        g = g[(g.time_ms==2999.9)&(g.outcome=='all')]
        a.bar(LEVELS,100*g.gap_above_10hz/g.paths,width=3.6,color=BLUE)
        a.set(ylabel='All paths (%)',ylim=(0,106))
        lvl(a)
    export(fig,out,'persistence')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=HERE/'files')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for draw in (compare,grid,formation,readout,repeats,post,after):
        draw(args.source,args.out)
