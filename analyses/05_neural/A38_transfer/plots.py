"""Make five vector figures from the public A38 tables. Physical width 173.8 mm."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

INK, SUB, BLUE, TEAL, RUST = '#1E364C','#435E72','#245FA1','#00786C','#AB5528'
GRAY = '#8EA6B6'
WIDTH = 173.8
TASKS = ['3class','4class']
NAMES = ['Three choices','Four choices']
CATS = [['cow','dog','horse'],['car','cow','cup','pear']]
LEVELS = [68,74,80,86,92]
COLORS = ['#193F75','#357DA3','#008777','#BD702A','#953F56']
SYMS = ['o','s','^','D','v']
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,
    'axes.edgecolor':'#8DA0AD','axes.labelcolor':INK,'text.color':INK,
    'xtick.color':SUB,'ytick.color':SUB,'xtick.major.size':2.2,'ytick.major.size':2.2,
    'xtick.major.width':.6,'ytick.major.width':.6,'lines.linewidth':1.05,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'transfer-r10',
    'axes.unicode_minus':False,'figure.facecolor':'white'})


def sheet(h):
    return plt.figure(figsize=(WIDTH/25.4,h/25.4))


def axis(fig, col, top, letter, heading, height=31):
    h = fig.get_figheight()*25.4
    x = col*87
    for offset, label, size in [(1.6,letter,10.5),(7.6,heading,9)]:
        fig.text((x+offset)/WIDTH,1-(top-5.4)/h,label,fontsize=size,weight='bold',va='center')
    a=fig.add_axes(((x+16)/WIDTH,1-(top+height)/h,67/WIDTH,height/h))
    a.set_axisbelow(True)
    a.grid(axis='y',lw=.5,color='#DBE4EB')
    return a


def export(fig,dst,key):
    for ext,meta in [('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None})]:
        fig.savefig(dst/(key+'.'+ext),metadata=meta)
    plt.close(fig)


def points(a,x,y,color,mark='o',**kw):
    a.plot(x,y,color=color,marker=mark,ms=3.35,mew=.35,mec='white',**kw)


def legend(fig, labels, colors, y=4, bars=False):
    handles = [(Patch(facecolor=c) if bars else Line2D([],[],color=c,marker=SYMS[i],ms=3.3))
               for i,c in enumerate(colors)]
    fig.legend(handles, labels, loc='center', ncol=len(labels), frameon=False,
               bbox_to_anchor=(.5,1-y/(fig.get_figheight()*25.4)),handlelength=1.5,
               handletextpad=.5,columnspacing=1.7)



def read(src, name):
    return pd.read_csv(src/(name+'.csv'))


def levels(d,t):
    z=d[(d.task==t)&(d.category=='all')&(d.replacement_pct!='all')].copy()
    z['level']=z.replacement_pct.astype(int)
    return z.sort_values('level')


def xaxis(a):
    a.set(xticks=LEVELS,xlim=(66.5,93.5),xlabel='Pixel replacement (%)')


def linekey(fig,names,colors,y,styles):
    handles=[Line2D([],[],lw=1.1,color=c,ls=s) for c,s in zip(colors,styles)]
    fig.legend(handles,names,loc='center',frameon=False,ncol=len(names),
        bbox_to_anchor=(.5,1-y/(fig.get_figheight()*25.4)),handlelength=2.4,columnspacing=1.8)


def rates(src,dst):
    d=read(src,'timecourse')
    windows=read(src,'windows')
    fig=sheet(164)
    cols=[TEAL,RUST,BLUE]
    styles=['-','--',':']
    linekey(fig,['Target','Strongest rival','Mean rival'],cols,4,styles)
    for i,task in enumerate(TASKS):
        for r,l in enumerate([68,92]):
            a=axis(fig,i,17+51*r,'ABCD'[2*r+i],NAMES[i]+f'   /   {l}% replacement')
            q=d[(d.task==task)&(d.category=='all')&(d.replacement_pct==str(l))].sort_values('bin')
            a.axvspan(0,35,facecolor='#DFEBF2',zorder=0)
            bins=np.r_[q.start_ms.to_numpy()-66.7,500]
            for j,col in enumerate(['target_hz','strongest_rival_hz','average_rival_hz']):
                a.stairs(q[col].to_numpy(),bins,baseline=None,color=cols[j],ls=styles[j],lw=1.05)
            end=[520,210][r]
            assert q[['target_hz','strongest_rival_hz','average_rival_hz']].to_numpy().max() < end
            a.set(xlim=(0,500),ylim=(-.02*end,end),yticks=([0,150,300,450],[0,50,100,150,200])[r],
                  xticks=[0,100,200,300,400,500],ylabel='Input rate (Hz)',xlabel='Time from input onset (ms)')
        a=axis(fig,i,119,'EF'[i],NAMES[i]+'   /   Timing',30)
        w=levels(windows[windows.window=='whole'],task)
        for j,(v,name) in enumerate([('input_onset_ms','First input'),('target_peak_at_ms','Peak target rate')]):
            points(a,LEVELS,w[v],[BLUE,TEAL][j],SYMS[j],label=name)
        a.set(ylim=(-4,179),yticks=[0,50,100,150],ylabel='Time from 66.7 ms (ms)')
        a.legend(frameon=False,loc='upper left',handlelength=1.35,borderaxespad=.1,labelspacing=.22)
        xaxis(a)
    export(fig,dst,'rates')


def matrix(a,arr,xlabels,ylabels,scale,dec=2):
    # Diverging colors share a single midpoint and fixed extremes across panels.
    pos=LinearSegmentedColormap.from_list('pos',['#F5F8FA','#ABD8D3','#006B68'])
    neg=LinearSegmentedColormap.from_list('neg',['#F5F8FA','#F0C5AA','#AE4622'])
    for (y,x),v in np.ndenumerate(arr):
        f=min(1.,abs(v)/scale) if np.isfinite(v) else 0.
        color=(pos if v>=0 else neg)(float(f))
        a.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=color if np.isfinite(v) else '#DFE7EB',
                              edgecolor='white',lw=1))
        label=f'{v:.{dec}f}' if np.isfinite(v) else '–'
        if label=='-0.00':
            label='0.00'
        a.text(x,y,label,color='white' if f>.76 else '#142F42',ha='center',va='center',fontsize=8)
    a.set(xticks=range(len(xlabels)),xticklabels=xlabels,yticks=range(len(ylabels)),yticklabels=ylabels,
          xlim=(-.5,len(xlabels)-.5),ylim=(len(ylabels)-.5,-.5))
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=2)
    a.grid(False)


def margins(src,dst):
    cells=read(src,'transfer_cells')
    opts=read(src,'option_bins')
    fig=sheet(161)
    for i,task in enumerate(TASKS):
        c=cells[cells.task==task]
        for r,field in enumerate(['early_target_minus_best','early_target_minus_avg']):
            a=axis(fig,i,10+48*r,'ABCD'[r*2+i],NAMES[i]+'   /   '+['Strongest rival','Mean rival'][r],31)
            values=c.pivot(index='category',columns='replacement_pct',values=field).loc[CATS[i],LEVELS].values
            matrix(a,values,[str(x)+'%' for x in LEVELS],[x.capitalize() for x in CATS[i]],5.)
        target,lev=[('cow',80),('cup',92)][i]
        a=axis(fig,i,107,'EF'[i],NAMES[i]+f'   /   {target.capitalize()} at {lev}%',38)
        subset=opts[(opts.task==task)&(opts.category==target)&(opts.replacement_pct==lev)&(opts.bin<=6)]
        a.axvspan(0,35,color='#DFEBF2',zorder=0)
        order=[target]+[c for c in CATS[i] if c!=target]
        for j,name in enumerate(order):
            q=subset[subset.option==name].sort_values('bin')
            a.plot(np.r_[0,q.end_ms-66.7],np.r_[0,q.cumulative_events],color=[TEAL,BLUE,RUST,'#714C9A'][j],
                   lw=1.1,linestyle=['-','--',':','-.'][j],label=name.capitalize())
        a.set(xlim=(0,100),xticks=[0,20,40,60,80,100],ylim=(-.4,23),yticks=[0,5,10,15,20],
              xlabel='Time from input onset (ms)',ylabel='Expected events')
        a.legend(loc='upper left',frameon=False,handlelength=1.8,borderaxespad=.15,labelspacing=.18)
    export(fig,dst,'margins')


def shape(src,dst):
    s=read(src,'shape')
    c=read(src,'leader_changes')
    d=read(src,'windows')
    fig=sheet(160)
    legend(fig,NAMES,[BLUE,TEAL])
    items=[('Mean rate summed over options','Sum of rates (Hz)',[0,40,80,120,160]),
           ('Duration of target lead','Target leads (ms)',[0,100,200,300,400]),
           ('Strong concentration','Active bins (%)',[0,25,50,75,100]),
           ('Strong rival leads','Active bins (%)',[0,10,20,30]),
           ('Tied leaders','Active bins (%)',[0,2,4,6,8]),
           ('Final count vs. integrated input','Different leader (%)',[0,10,20,30])]
    axs=[]
    for j,(title,yname,ticks) in enumerate(items):
        a=axis(fig,j%2,17+(j//2)*50,'ABCDEF'[j],title,29.5)
        a.set(yticks=ticks,ylabel=yname,ylim=(-.035*ticks[-1],1.08*ticks[-1]))
        xaxis(a)
        axs.append(a)
    for i,t in enumerate(TASKS):
        a,b,h=[levels(z[z.window=='whole'],t) for z in [s,c,d]]
        for j,v in enumerate([h.total_mean_hz,h.target_lead_ms,a.top95_pct,100*a.rival_top95/a.active_bins,
                              100*a.ties/a.active_bins,b.changed_pct]):
            points(axs[j],LEVELS,v,[BLUE,TEAL][i],SYMS[i])
    export(fig,dst,'shape')


def exposure(src,dst):
    d=read(src,'exposure_summary')
    b=read(src,'exposure_intervals')
    cut=read(src,'cutoffs')
    fig=sheet(163)
    legend(fig,NAMES,[BLUE,TEAL])
    fields=['median_crossing_ms','mean_exposure_pct','early_match_pct','choice_match_pct']
    headings=['Recorded decision time','Input received by decision','Agreement at 101.7 ms','Agreement at decision']
    ticks=[[100,150,200,250],[25,35,45,55],[40,60,80,100],[90,95,100]]
    lims=[(90,260),(24,58),(32,103),(88,101.5)]
    for j,col in enumerate(fields):
        a=axis(fig,j%2,17+(j//2)*51,'ABCD'[j],headings[j])
        for i,t in enumerate(TASKS):
            q=levels(d,t)
            if j:
                sub=levels(b[b.metric==col],t)
                a.fill_between(LEVELS,sub.lower95,sub.upper95,color=[BLUE,TEAL][i],alpha=.14,lw=0)
            points(a,LEVELS,q[col],[BLUE,TEAL][i],SYMS[i])
        a.set(ylim=lims[j],yticks=ticks[j],ylabel=['Median time (ms)','Exposure (%)','Choices matched (%)','Choices matched (%)'][j])
        xaxis(a)
    for i,t in enumerate(TASKS):
        a=axis(fig,i,119,'EF'[i],NAMES[i]+'   /   Cutoff check',29)
        order=['before_dwell','common','first_crossing','own_crossing']
        q=cut[(cut.task==t)&(cut.category=='all')&(cut.replacement_pct=='all')].set_index('boundary').loc[order]
        for j,p in enumerate(q.match_pct):
            a.bar(j,p,color=[BLUE,TEAL][i],width=.56)
            a.text(j,p-6,f'{p:.1f}',fontsize=8,color='white',ha='center',va='top')
        a.set(ylim=(0,105),yticks=[0,25,50,75,100],ylabel='Choices matched (%)',
              xticks=range(4),xticklabels=['90.9 ms','101.7 ms','First per\nimage','Own\nchoice'])
    export(fig,dst,'exposure')


def rivals(src,dst):
    b=read(src,'rival_bins')
    r=read(src,'rival_association')
    fig=sheet(165)
    legend(fig,['Human','Wang'],[RUST,BLUE])
    for i,t in enumerate(TASKS):
        for j,adj in enumerate(['raw','centered']):
            q=b[(b.task==t)&(b.through_ms==101.7)&(b.adjustment==adj)].sort_values('bin')
            a=axis(fig,i,17+52*j,'ABCD'[2*j+i],NAMES[i]+'   /   '+['Raw','Within condition'][j])
            a.axvline(0,ls=':',color=GRAY,lw=.7)
            if j:
                a.axhline(0,color=GRAY,lw=.7)
            for ix,name in enumerate(['human_pct','wang_pct']):
                a.plot(q.mean_dose_difference,q[name],ls='none',mec='white',mew=.35,
                       marker=SYMS[ix],ms=4.1,color=[RUST,BLUE][ix])
            a.set(xlabel=['Rival minus target (events)','Centered difference (events)'][j],
                  ylabel=['Rival choices (%)','Centered choices (pp)'][j],
                  ylim=[[(-3,75),(-.7,19)],[(-21,55),(-5,10)]][j][i],
                  yticks=[[[0,20,40,60],[0,5,10,15]],[[-20,0,20,40],[-4,0,4,8]]][j][i])
        a=axis(fig,i,121,'EF'[i],NAMES[i]+'   /   Wang, centered r',32)
        z=r[(r.task==t)&(r.through_ms==101.7)&(r.adjustment=='centered')&(r.population=='wang')&(r.target!='all')]
        arr=z.pivot(index='target',columns='rival',values='r').loc[CATS[i],CATS[i]].values
        names=[n.capitalize() for n in CATS[i]]
        matrix(a,arr,names,names,.6,3)
    export(fig,dst,'rivals')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'files')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for weight in ['normal','bold']:
        font_manager.findfont(font_manager.FontProperties(family='Arial',weight=weight),fallback_to_default=False)
    for plot in [rates,margins,shape,exposure,rivals]:
        plot(args.source,args.out)
