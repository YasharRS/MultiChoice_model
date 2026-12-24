"""Plot aggregate human behavior. PDF and editable SVG use the same physical dimensions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

INK = '#203548'
SUB = '#465E71'
BLUE, GREEN = '#205E9E', '#00786C'
PALETTE = {'cow': '#167C74', 'dog': '#315C9C', 'horse': '#BA6526',
           'car': '#315C9C', 'cup': '#A85220', 'pear': '#77549C'}
MARKERS = {'cow': 'o', 'dog': 's', 'horse': '^', 'car': 's', 'cup': '^', 'pear': 'D'}
TASKS = ['3class', '4class']
NAMES = ['Three choices', 'Four choices']
LEVELS = [68, 74, 80, 86, 92]
CATS = [['cow','dog','horse'], ['car','cow','cup','pear']]
COLORS = [BLUE, GREEN]
WIDTH = 173.8
mpl.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.titlesize':9,
    'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.6,
    'axes.edgecolor':'#90A2AD','axes.labelcolor':INK,'text.color':INK,
    'xtick.color':SUB,'ytick.color':SUB,'axes.titlecolor':INK,
    'xtick.major.size':2.2,'ytick.major.size':2.2, 'xtick.major.width':.6,
    'ytick.major.width':.6,'lines.linewidth':1.05,'pdf.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'R10-human','axes.unicode_minus':False,'figure.facecolor':'white'})


def fig_at(h):
    return plt.figure(figsize=(WIDTH/25.4, h/25.4))


def axes(fig,x,y,w,h):
    """All dimensions are measured in millimeters from the top left."""
    height=fig.get_figheight()*25.4
    a=fig.add_axes((x/WIDTH,1-(y+h)/height,w/WIDTH,h/height))
    a.grid(axis='y',color='#DDE6EB',lw=.52)
    a.set_axisbelow(True)
    return a


def label(fig,x,y,text,**kw):
    fig.text(x/WIDTH,1-y/(fig.get_figheight()*25.4),text,va='center',**kw)


def heading(fig,x,y,letter,text):
    label(fig,x,y,letter,fontsize=10.5,fontweight='bold')
    label(fig,x+6,y,text,fontsize=9,fontweight='bold')


def export(fig,dst,key):
    fig.canvas.draw()
    for fmt,meta in [('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None})]:
        fig.savefig(dst/f'{key}.{fmt}',format=fmt,metadata=meta)
    plt.close(fig)


def panel_key(fig,ix,y,show_mean=False):
    cats=CATS[ix]
    handles=[Line2D([],[],color=PALETTE[c],marker=MARKERS[c],markersize=3.5,
                    label=c.capitalize()) for c in cats]
    if show_mean:
        handles.append(Line2D([],[],color=INK,ls='--',label='Mean',lw=1.0))
    fig.legend(handles=handles,ncol=len(handles),loc='center',
               bbox_to_anchor=((46 if ix==0 else 133)/WIDTH,1-y/(fig.get_figheight()*25.4)),
               frameon=False,handlelength=1.35,handletextpad=.36,columnspacing=.84)


def style_level(a,yl,lim,ticks,xlabel=True):
    a.set(xlim=(66.5,93.5),xticks=LEVELS,ylim=lim,yticks=ticks,ylabel=yl)
    if xlabel:a.set_xlabel('Pixel replacement (%)',labelpad=2)


def curves(src,dst):
    cells=pd.read_csv(src/'human_cells.csv')
    means=pd.read_csv(src/'level_means.csv')
    fig=fig_at(165)
    rows=[('accuracy_pct','Accuracy (%)',(30,103),[40,60,80,100]),
          ('departure_ms','Departure (ms)',(360,945),[400,550,700,850]),
          ('confidence','Confidence (0–100)',(30,96),[40,55,70,85])]
    for col,task in enumerate(TASKS):
        panel_key(fig,col,4,True)
        for r,(k,name,lim,ticks) in enumerate(rows):
            y=17+47*r
            heading(fig,1.6+col*87,y-5.4,chr(65+2*r+col),NAMES[col])
            ax=axes(fig,16.5+col*87,y,67.5,34.5)
            for c in CATS[col]:
                d=cells[(cells.task==task)&(cells.category==c)].sort_values('replacement_pct')
                ax.plot(d.replacement_pct,d[k],marker=MARKERS[c],color=PALETTE[c],ms=3.4,
                        markeredgecolor='white',markeredgewidth=.36)
            m=means[means.task==task].sort_values('replacement_pct')
            ax.fill_between(LEVELS, m[k+'_lo95'],m[k+'_hi95'], color='#E5EBF0',zorder=.2)
            ax.plot(LEVELS,m[k],color=INK,ls=(0,(3,2)),lw=1.05)
            style_level(ax,name,lim,ticks,r==2)
    export(fig,dst,'profiles')


def errors(src,dst):
    choices=pd.read_csv(src/'choices.csv')
    bias=pd.read_csv(src/'response_bias.csv')
    fig=fig_at(152)
    cmap=LinearSegmentedColormap.from_list('choice',['#F4F8FA','#AACFDC','#3F8EA4','#174A67'])
    for ix,task in enumerate(TASKS):
        y=10 if ix==0 else 48
        names=CATS[ix]
        heading(fig,1.8,y-6.7,chr(65+ix),NAMES[ix]+'   /   Row percentages')
        for i,level in enumerate(LEVELS):
            cells=choices[(choices.task==task)&(choices.replacement_pct==level)]
            vals=cells.pivot(index='target',columns='response',values='response_pct').loc[names,names]
            n=len(names)
            a=axes(fig,11.5+i*32.65,y+2,30.1,6.3*n)
            a.set(xlim=(0,n),ylim=(n,0))
            a.set_xticks(np.arange(n)+.5, [c.capitalize() for c in names])
            a.set_yticks(np.arange(n)+.5, [c.capitalize() for c in names] if i==0 else ['']*n)
            a.tick_params(length=0,pad=2)
            a.set_title(f'{level}%',pad=2,fontsize=8,fontweight='bold')
            a.grid(False)
            for s in a.spines.values():s.set_visible(False)
            for v in range(n):
                for j in range(n):
                    z=vals.iloc[v,j]
                    a.add_patch(Rectangle((j,v),1,1,fc=cmap(z/100),ec='white',lw=.6))
                    a.text(j+.5,v+.5,f'{z:.1f}',ha='center',va='center',fontsize=8,
                           color='white' if z>=63 else INK)
        x=16.5+ix*87
        panel_key(fig,ix,97)
        heading(fig,1.8+ix*87,89,chr(67+ix),NAMES[ix]+'   /   Response bias')
        a=axes(fig,x,103,67.5,34.5)
        for cat in names:
            d=bias[(bias.task==task)&(bias.category==cat)].sort_values('replacement_pct')
            a.plot(LEVELS,d.difference_pp,color=PALETTE[cat],marker=MARKERS[cat],ms=3.3)
        a.axhline(0,lw=.7,color='#51677A',ls='--')
        limit=max(6.,np.ceil(bias.difference_pp.abs().max()/3)*3)
        style_level(a,'Chosen − presented (pp)',(-limit,limit),np.linspace(-limit,limit,5))
    export(fig,dst,'choices')


def between_tasks(fig,y):
    handles=[Line2D([],[],color=c,marker=m,markersize=3.5,label=n) for c,m,n in zip(
             COLORS,['o','s'],NAMES)]
    fig.legend(handles=handles,ncol=2,loc='center',
               bbox_to_anchor=(.5,1-y/(fig.get_figheight()*25.4)),
               frameon=False,handlelength=1.6,handletextpad=.5,columnspacing=2.2)


def intervals(a,x,d,value,i):
    a.errorbar(np.asarray(x,dtype=float)+(i-.5)*.055, d[value],
               yerr=np.array([d[value]-d.lower95,d.upper95-d[value]]),
               color=COLORS[i],marker=['o','s'][i],ms=3.5,capsize=1.7,
               elinewidth=.84,capthick=.78,markeredgewidth=.65)


def timing(src,dst):
    fig=fig_at(165)
    between_tasks(fig,4)
    names=['Departure distribution','Confidence discrimination','Accuracy by departure time',
           'Accuracy by confidence','Slowest minus fastest accuracy','Confidence on correct minus error trials']
    axs=[]
    for i,t in enumerate(names):
        col=i%2
        row=i//2
        heading(fig,1.5+col*87,11+row*52,chr(i+65),t)
        axs.append(axes(fig,16.5+col*87,17+row*52,67.5,33))
    def read(name):return pd.read_csv(src/(name+'.csv'))
    for i,task in enumerate(TASKS):
        tt=read('timing')
        for outcome in ('correct','error'):
            d=tt[(tt.task==task)&(tt.replacement_pct=='all')&(tt.outcome==outcome)].iloc[0]
            q=[10,30,50,70,90]
            axs[0].plot(q,[d[f'p{p}_ms'] for p in q],color=COLORS[i],
                        ls='-' if outcome=='correct' else '--',marker=['o','s'][i],ms=3.1)
        au=read('auroc2')
        d=au[(au.task==task)&(au.analysis!='AUROC2_before_C1')].set_index('analysis')
        d=d.loc[['AUROC2_overall','AUROC2_condition_balanced']]
        intervals(axs[1],[1,2],d,'mean',i)
        for n,name in enumerate(['accuracy_by_time','accuracy_by_confidence']):
            d=read(name)
            d=d[d.task==task]
            if n==0:d=d[d.replacement_pct=='all']
            intervals(axs[2+n],np.arange(1,6),d,'accuracy_pct',i)
        for n,(file,v) in enumerate([('timing_contrast','slow_minus_fast_pp'),
                                     ('confidence_gap','gap_points')]):
            d=read(file)
            d=d[(d.task==task)&(d.replacement_pct!='all')]
            intervals(axs[4+n],np.array(LEVELS)+(i-.5)*.42,d,v,i)
    axs[0].set(xlabel='Within-person percentile',ylabel='Departure (ms)',xticks=q,
               ylim=(200,1430),yticks=[300,600,900,1200])
    axs[0].legend(handles=[Line2D([],[],color=INK,label='Correct'),
                            Line2D([],[],color=INK,label='Error',ls='--')],
                  frameon=False,loc='upper left',borderaxespad=.1,handlelength=1.7)
    axs[1].set(xlim=(.62,2.38),xticks=[1,2],xticklabels=['Overall','Within condition'],
               ylabel='AUROC2',ylim=(.48,.92),yticks=[.5,.6,.7,.8,.9])
    axs[1].axhline(.5,ls=':',color=SUB,lw=.7)
    for n,kind in enumerate(['Departure quintile (fast to slow)','Confidence quintile (low to high)']):
        axs[2+n].set(xticks=np.arange(1,6),ylim=(30,102),yticks=[40,60,80,100],
                     ylabel='Accuracy (%)',xlabel=kind,xlim=(.7,5.3))
    style_level(axs[4],'Accuracy gap (pp)',(-40,4),[-40,-30,-20,-10,0])
    axs[4].axhline(0,color=SUB,ls=':',lw=.7)
    style_level(axs[5],'Confidence gap (points)',(0,40),[0,10,20,30,40])
    export(fig,dst,'timing_confidence')


def orders(src,dst):
    fig=fig_at(139)
    between_tasks(fig,4)
    blocks=pd.read_csv(src/'quality_blocks.csv')
    quant=pd.read_csv(src/'quality_participants.csv')
    names=['Accuracy (%)','Departure (ms)','Confidence (0–100)']
    ticklists=[[45,55,65,75,85,95],[400,500,600,700,800],[55,65,75,85,95]]
    qlim=[(30,103),(200,1160),(35,103)]
    ticks=[[40,60,80,100],[200,400,600,800,1000],[40,55,70,85,100]]
    for j,measure in enumerate(['A_pp','D_ms','C_points']):
        heading(fig,1.6+87*0,11+41*j,chr(65+j*2),'Across blocks')
        heading(fig,88.6,11+41*j,chr(66+j*2),'Across participants')
        a=axes(fig,16.5,16+41*j,67.5,27)
        q=axes(fig,106,16+41*j,64.5,27)
        for i,task in enumerate(TASKS):
            d=blocks[(blocks.support=='DT3_C1')&(blocks.outcome==measure)&
                     (blocks.task==task)&(blocks.segment.str.startswith('block'))].sort_values('segment')
            a.errorbar(np.array([1,2,3])+(i-.5)*.045,d['mean'],yerr=d.SEM,marker=['o','s'][i],
                       ms=3.5,color=COLORS[i],capsize=2,elinewidth=.8)
            row=quant[(quant.task==task)&(quant.measure==measure)].iloc[0]
            y=1-i
            q.hlines(y,row.p10,row.p90,colors=COLORS[i],lw=1)
            q.hlines(y,row.p25,row.p75,colors=COLORS[i],lw=5)
            q.plot(row.p50,y,marker='o',color='white',ms=4.3,mec=COLORS[i],mew=1)
            assert row.p10 >= qlim[j][0] and row.p90 <= qlim[j][1], (task,measure,row)
        a.set(xticks=[1,2,3],xticklabels=['Block 1','Block 2','Block 3'],ylabel=names[j],
              xlim=(.71,3.29),yticks=ticklists[j])
        pad = 44 if j == 1 else 4
        a.set_ylim(ticklists[j][0]-pad,ticklists[j][-1]+pad)
        q.grid(False)
        q.grid(axis='x',color='#DFE7ED',lw=.55)
        q.set(xticks=ticks[j],xlim=qlim[j],yticks=[1,0],yticklabels=['3 choices','4 choices'],
              xlabel=names[j],ylim=(-.55,1.55))
        q.spines['left'].set_visible(False)
        q.tick_params(axis='y',length=0)
    export(fig,dst,'blocks')


def main(src,dst):
    for weight in ('normal','bold'):
        font_manager.findfont(font_manager.FontProperties(family='Arial',weight=weight),fallback_to_default=False)
    dst.mkdir(exist_ok=True,parents=True)
    for render in (curves,errors,timing,orders):
        render(src,dst)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'files')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    main(args.source,args.out)
