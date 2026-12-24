"""Make five vector figures from the public A37 tables. Physical width 173.8 mm."""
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
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'vision-r10',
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


def learning(src,dst):
    df=pd.read_csv(src/'learning_channels.csv')
    fig=sheet(119)
    legend(fig,['Initial weight mass','Winner events','Absolute weight change'],
           [GRAY,BLUE,TEAL],bars=True)
    for i,t in enumerate(TASKS):
        d=df[(df.task==t)&(df.teaching_group!='all')].set_index('teaching_group').loc[CATS[i]]
        x=np.arange(len(d))
        a=axis(fig,i,18,'AB'[i],NAMES[i],34)
        for j,field in enumerate(('initial_mass_pct','winner_pct','abs_change_pct')):
            a.bar(x+(j-1)*.235,d[field],width=.212,color=[GRAY,BLUE,TEAL][j])
        a.set(xticks=x,xticklabels=[c.capitalize() for c in d.index],ylim=(0,103),
              yticks=[0,25,50,75,100],ylabel='Share of layer total (%)')
        a=axis(fig,i,71,'CD'[i],NAMES[i]+'   /   Net change',33)
        a.axhline(0,color=SUB,lw=.6)
        a.bar(x,d.net_mass_change_pct,width=.47,
              color=[TEAL if v>0 else RUST for v in d.net_mass_change_pct])
        for j,v in enumerate(d.net_mass_change_pct):
            a.text(j,v+(2 if v>0 else 4),f'{v:+.1f}',ha='center',
                   color=INK if v>0 else 'white',fontsize=8)
        a.set(xticks=x,xticklabels=[c.capitalize() for c in d.index],ylim=(-75,27),
              yticks=[-60,-40,-20,0,20],ylabel='Mass change (%)',xlabel='Teaching group')
    export(fig,dst,'learning')


def onset(src,dst):
    df=pd.read_csv(src/'representation_time.csv')
    stability=pd.read_csv(src/'stability.csv')
    fig=sheet(165)
    legend(fig,[str(l)+'% replacement' if j==0 else str(l)+'%' for j,l in enumerate(LEVELS)],COLORS)
    for i,t in enumerate(TASKS):
        for row,field in enumerate(('active_pct','new_pct')):
            a=axis(fig,i,17+row*51,'ABCD'[row*2+i],NAMES[i])
            for j,l in enumerate(LEVELS):
                d=df[(df.task==t)&(df.category=='all')&(df.replacement_pct==l)]
                points(a,d.bin,d[field],COLORS[j],SYMS[j],markevery=[2,4,9,14,19,24,29])
            a.set(ylabel=['Active so far (%)','Newly active (%)'][row],
                  ylim=[(-1,82),(-.3,19)][row],yticks=([0,20,40,60,80],[0,5,10,15])[row],
                  xlabel='Conv3 bin',xticks=[1,5,10,15,20,25,30],xlim=(.55,30.45))
        a=axis(fig,i,120,'EF'[i],NAMES[i]+'   /   Preference retained',30)
        for j,cut in enumerate([5,30]):
            d=stability[(stability.task==t)&(stability['subset']=='all')&(stability.bin==cut)]
            points(a,LEVELS,d.stable_pct,[BLUE,TEAL][j],SYMS[j],label=f'Bin {cut}')
        a.set(ylabel='Same top category (%)',xlabel='Pixel replacement (%)',xticks=LEVELS,
              ylim=(35,104),yticks=[40,60,80,100])
        a.legend(frameon=False,loc='lower left',handlelength=1.5,borderaxespad=.05)
    export(fig,dst,'onset')


def pools(src,dst):
    df=pd.read_csv(src/'pool_response.csv')
    ol=pd.read_csv(src/'overlap.csv')
    fig=sheet(161)
    cm=LinearSegmentedColormap.from_list('level',['#F1F6F9','#79BABB','#135378'])
    for i,t in enumerate(TASKS):
        cats=CATS[i]
        for row,title in enumerate(('By bin 5 (%)','By bin 30 (%)','Shared sites (count)')):
            a=axis(fig,i,10+row*52,'ABCDEF'[row*2+i],NAMES[i]+'   /   '+title,34)
            a.grid(False)
            if row<2:
                d=df[(df.task==t)&(df.bin==[5,30][row])]
                tab=d.pivot_table(index='pool',columns='target',values='active_pct')
            else:
                tab=ol[ol.task==t].pivot(index='pool',columns='other',values='shared')
            vals=tab.loc[cats,cats].to_numpy()
            for (y,x),v in np.ndenumerate(vals):
                value=v/80 if row<2 else (.99 if x==y else v/12)
                a.add_patch(Rectangle((x-.5,y-.5),1,1,fc=cm(min(1.,float(value))),ec='white',lw=1))
                a.text(x,y,f'{v:.1f}' if row<2 else str(int(v)),va='center',ha='center',
                       color='white' if value>.74 else '#102535',weight='bold' if x==y else 'normal')
            labels=[s.capitalize() for s in cats]
            a.set(xlim=(-.5,len(cats)-.5),ylim=(len(cats)-.5,-.5),
                  xticks=range(len(cats)),yticks=range(len(cats)),xticklabels=labels,yticklabels=labels)
            a.spines[:].set_visible(False)
            a.tick_params(length=0,pad=2)
    export(fig,dst,'pools')


def geometry(src,dst):
    df=pd.read_csv(src/'representation_similarity.csv')
    cow=pd.read_csv(src/'matched_cow.csv')
    fig=sheet(164)
    legend(fig,['Same object','Same category, different objects','Different categories'],[RUST,TEAL,BLUE])
    for i,t in enumerate(TASKS):
        for r,cut in enumerate([5,30]):
            a=axis(fig,i,17+r*51,'ABCD'[2*r+i],NAMES[i]+f'   /   Bin {cut}')
            for j,rel in enumerate(['same_object','same_category','other_category']):
                d=df[(df.task==t)&(df.bin==cut)&(df.representation=='spatial')&(df.relation==rel)]
                points(a,LEVELS,d.cosine,[RUST,TEAL,BLUE][j],SYMS[j],ls=['-','--',':'][j])
            a.set(xticks=LEVELS,ylim=(.18,1.01),yticks=[.2,.4,.6,.8,1],
                  xlabel='Pixel replacement (%)',ylabel='Spatial cosine')
    for i,cut in enumerate([5,30]):
        a=axis(fig,i,119,'EF'[i],f'Identical cow images   /   Bin {cut}',30)
        d=cow[cow.measure==f'active{cut}_pct']
        for j,name in enumerate(['three_choice','four_choice']):
            points(a,LEVELS,d[name],[BLUE,TEAL][j],SYMS[j],label=NAMES[j])
        a.set(xticks=LEVELS,ylim=(10,81),yticks=[20,40,60,80],
              xlabel='Pixel replacement (%)',ylabel='Active sites (%)')
        a.legend(frameon=False,loc='lower left',borderaxespad=.05,handlelength=1.3)
    export(fig,dst,'geometry')


def evidence(src,dst):
    d=pd.read_csv(src/'early_circuit.csv')
    options=pd.read_csv(src/'option_shares.csv')
    cow=pd.read_csv(src/'cow_timing.csv')
    fig=sheet(162)
    legend(fig,NAMES,[BLUE,TEAL])
    for j,field in enumerate(('object_mean_dose_margin','object_mean_circuit_margin')):
        a=axis(fig,j,17,'AB'[j],['Input through 101.7 ms','Wang activity at 101.7 ms'][j],32)
        a.axhline(0,color=SUB,lw=.5,ls=':')
        for i,t in enumerate(TASKS):
            points(a,LEVELS,d[d.task==t][field],[BLUE,TEAL][i],SYMS[i])
        a.set(xticks=LEVELS,ylim=[(-.2,4),(-.015,.25)][j],
              yticks=([0,1,2,3,4],[0,.05,.10,.15,.20,.25])[j],
              xlabel='Pixel replacement (%)',ylabel=['Input difference (events)','Activity share difference'][j])
    legend(fig,['Cow','Dog','Horse'],[TEAL,BLUE,RUST],y=67,bars=True)
    opts=options[(options.category=='cow')&(options.replacement_pct==80)&(options.task=='3class')]
    names=['cow','dog','horse']
    for i in range(2):
        a=axis(fig,i,80,'CD'[i],['Cow at 80%   /   Sensory input','Cow at 80%   /   Responses'][i],32)
        if i==0:
            vals=cow.pivot(index='through_ms',columns='option',values='mean_share_active_pct')[names].values
            labels=['101.7','114.7','566.7']
        else:
            vals=opts.set_index('response').loc[names,['human_pct','wang_pct']].values.T
            labels=['Human','Wang']
        x=np.arange(len(labels))
        for j in range(3):
            a.bar(x+(j-1)*.23,vals[:,j],width=.21,color=[TEAL,BLUE,RUST][j])
        a.set(xticks=x,xticklabels=labels,ylim=(0,77),yticks=[0,20,40,60],
              ylabel=['Input share (%)','Choices (%)'][i],xlabel='Through time (ms)' if not i else '')
    for i in range(2):
        a=axis(fig,i,135,'EF'[i],['Input leader matches choice','Matches among gate decisions'][i],17)
        q=cow[cow.option=='cow']
        n=q[['paths','at_gate'][i]].to_numpy()
        hit=q[['lead_matches','matches_at_gate'][i]].to_numpy()
        for j,x in enumerate(hit):
            a.barh(j,n[j],height=.76,color='#E4EDF3')
            a.barh(j,x,height=.76,color=BLUE)
            a.text(7,j,f'{x} / {n[j]}',color='white',va='center',fontsize=8)
        a.set(xticks=[],yticks=[0,1,2],yticklabels=['101.7','114.7','566.7'],
              ylim=(2.5,-.5),xlim=(0,n[0]),xlabel='Paths',ylabel='Time (ms)')
        a.grid(False)
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
    export(fig,dst,'evidence')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'files')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for weight in ['normal','bold']:
        font_manager.findfont(font_manager.FontProperties(family='Arial',weight=weight),fallback_to_default=False)
    for plot in [learning,onset,pools,geometry,evidence]:
        plot(args.source,args.out)
