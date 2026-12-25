"""Draw the R10 rival figure at its 173.8 x 100 mm print size from aggregate CSV tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
W,H = 173.8,100.
INK,GRAY,RULE = '#213345','#445C6A','#D7E2E8'
HUMAN,WANG,TEAL = '#1A1A1A','#397DB8','#007C79'
blue = LinearSegmentedColormap.from_list('rivals',['#F3F8FC','#C6E2F3','#76AED4','#356FA3','#103658'])
for wt in ('normal','bold'):
    font_manager.findfont(font_manager.FontProperties(family='Arial', weight=wt),fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.linewidth':.65,
    'axes.edgecolor':GRAY,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'r10-rivals'})
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,default=HERE/'files')
p.add_argument('--out',type=Path,required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
def read(key):
    z = pd.read_csv(args.data/f'rival_{key}.csv')
    return z[z.schedule=='all']
cells = read('cells')
rivals = read('rivals')
sm = read('summary').set_index('task')
levels = np.array([68,74,80,86,92])
fig = plt.figure(figsize=(W/25.4,H/25.4),facecolor='white')
def ax(x,y,w,h):
    return fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])
def label(x,y,value,size=8,weight='normal',color=INK,ha='left',**kwargs):
    fig.text(x/W,1-y/H,value,ha=ha,va='center',fontsize=size,weight=weight,color=color,**kwargs)
def heading(x,y,letter,text):
    label(x,y,letter,10.5,'bold')
    label(x+5.6,y,text,9,'bold')

heading(1.4,3.6,'A','Distance between error distributions')
heading(90,3.6,'B','Cup responses among pear errors')
heading(90,57.5,'C','Agreement on the same image')
left,right = 22.,84.
cw = (right-left)/5.
rh = 7.25
for j,pct in enumerate(levels):
    label(left+(j+.5)*cw,13.4,str(pct),ha='center')
label((left+right)/2,8.7,'Foreground replacement (%)',9,ha='center')
for task,y0,group in [('3class',16.5,'3 choices'),('4class',41,'4 choices')]:
    rows = cells[cells.task==task]
    categories = list(rows.target.unique())
    label(3.8,y0+rh*len(categories)/2.,group,size=8,rotation=90,ha='center',color=GRAY,weight='bold')
    for i,cat in enumerate(categories):
        label(left-1.8,y0+rh*(i+.5),cat.title(),ha='right')
        for j,pct in enumerate(levels):
            x = left+j*cw
            y = y0+i*rh
            distance = float(rows[(rows.target==cat)&(rows.replacement==pct)].tv_pp.iloc[0])
            fig.patches.append(Rectangle((x/W,1-(y+rh)/H),cw/W,rh/H,facecolor=blue(distance/100),
                                         edgecolor='white',linewidth=.8,transform=fig.transFigure,zorder=1))
            label(x+cw/2,y+rh/2,f'{distance:.1f}',8,ha='center',color=INK if distance<58 else 'white')
bar = ax(left,76,right-left,3.3)
bar.pcolormesh(np.arange(101),[0,1],np.arange(100)[None,:]+.5,cmap=blue,vmin=0,vmax=100,rasterized=False,edgecolors='face',linewidth=.32)
bar.set_xticks([0,25,50,75,100]);bar.set_yticks([]);bar.spines[:].set_visible(False)
bar.set_xlabel('Total variation (pp)',labelpad=2.8)

share = ax(105.5,10,64.5,29.5)
data = rivals[(rivals.target=='pear')&(rivals.rival=='cup')].sort_values('replacement')
assert np.array_equal(data.replacement,levels)
for field,name,col in [('human','Human',HUMAN),('wang','Wang',WANG)]:
    share.plot(levels,data[field+'_error_share_pct'],color=col,lw=1.05,label=name)
share.set_xticks(levels);share.set_xlim(67,93)
share.set_yticks([0,25,50,75,100]);share.set_ylim(-6,103)
share.set_xlabel('Foreground replacement (%)',labelpad=2.8);share.set_ylabel('Cup share (%)',labelpad=2)
share.grid(axis='y',lw=.45,color=RULE);share.set_axisbelow(True)
share.legend(frameon=False,ncols=2,fontsize=8,loc='center left',bbox_to_anchor=(.045,.34),handlelength=1.75,
             handletextpad=.55,columnspacing=1.3,borderaxespad=0,borderpad=0)

forest = ax(117.5,64.4,52.5,19.4)
forest.axvline(0,ls=(0,(3,2)),lw=.75,color=GRAY)
for y,k in ((1,'3class'),(0,'4class')):
    r = sm.loc[k]
    x,lo,hi = r.excess_pp,r.excess_lower95,r.excess_upper95
    forest.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=TEAL,fmt='o',markersize=4.2,lw=1,elinewidth=1,capsize=2.8,capthick=.85)
    label(91,64.4+(1.6-y)/2.2*19.4-1.85,f'{k[0]} choices',8)
    label(91,64.4+(1.6-y)/2.2*19.4+1.6,f'{int(r.shared_images)} images',7.5,color=GRAY)
forest.set_yticks([]);forest.set_ylim(-.6,1.6)
forest.spines['left'].set_visible(False);forest.set_xlim(-5.8,10.8);forest.set_xticks([-5,0,5,10])
forest.set_xlabel('Matched − expected (pp)',labelpad=2.8)

for fmt in ('pdf','svg'):
    md = {'CreationDate':None,'ModDate':None} if fmt=='pdf' else {'Date':None}
    fig.savefig(args.out/f'rival_agreement.{fmt}',metadata=md)
plt.close(fig)
