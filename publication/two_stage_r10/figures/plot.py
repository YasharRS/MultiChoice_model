"""Draw both figures at their intended physical size. SVG text stays editable."""
from pathlib import Path
SOURCE=Path(__file__).resolve().parent
HERE=Path.cwd()/'regenerated_r10_figures'
HERE.mkdir(exist_ok=True)
METRICS=['accuracy_pp','DT_ms','C_points']
X=[68,74,80,86,92]
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np, pandas as pd, json
for font in ['arial','arialbd']:
    p=Path('C:/Windows/Fonts')/(font+'.ttf')
    if p.exists():fm.fontManager.addfont(p)
assert fm.findfont('Arial',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,
  'svg.hashsalt':'two-stage-R10','axes.unicode_minus':True,'axes.linewidth':.65,
  'pdf.use14corefonts':False,'lines.dash_capstyle':'butt','lines.solid_capstyle':'round',
  'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.65,'ytick.major.width':.65,
  'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white','savefig.facecolor':'white'})
BLACK='#1A1A1A';SLATE='#253D53';GRAY='#546878';AX='#485F72';RULE='#D1DCE3'
BLUE='#397DB8';ORANGE='#C25211';TEAL='#086455';RUST='#9E422D'
SERIES={'human':BLACK,'two_stage':BLUE}
labels=['Accuracy (%)','Decision time (ms)','Confidence (0–100)']
MM=72/25.4
W=173.8*MM
xs=np.array(X,float)
df=pd.read_csv(SOURCE/'curves.csv',encoding='utf-8-sig')
meta={}
def limits(v,j):
    low=min((v[s]-v[s+'_sem']).min() for s in SERIES)
    high=max((v[s]+v[s+'_sem']).max() for s in SERIES)
    pad=.090*(high-low)
    lo=low-pad;hi=high+pad
    steps=[2.5,5,10,15,20,25,50,75,100,125,150]
    valid=[]
    for step in steps:
        ticks=np.arange(np.ceil(lo/step),np.floor(hi/step)+1)*step
        if j!=1:ticks=ticks[(ticks>=0)&(ticks<=100)]
        if len(ticks)>=2:valid.append((abs(len(ticks)-4)+.1*(step in [2.5,15,75,125]),ticks))
    ticks=min(valid,key=lambda d:d[0])[1]
    lo=min(lo,ticks[0]-.035*(hi-lo));hi=max(hi,ticks[-1]+.035*(hi-lo))
    assert lo<low<=high<hi
    return lo,hi,ticks
def draw(k):
    t=f'{k}class'; cats=df.loc[df.task==t,'category'].drop_duplicates().tolist()
    assert len(cats)==k
    name='fit_'+t
    hmm=151 if k==3 else 195
    H=hmm*MM
    fig=plt.figure(figsize=(173.8/25.4,hmm/25.4),dpi=150)
    def txt(x,y,s,sz=8,col=SLATE,ha='center',weight='normal',angle=0,**opt):
        return fig.text(x/W,1-y/H,s,ha=ha,va='center',fontsize=sz,color=col,rotation=angle,weight=weight,**opt)
    def ln(x1,y1,x2,y2,color=RULE,lw=.55,**style):
        fig.add_artist(Line2D([x1/W,x2/W],[1-y1/H,1-y2/H],color=color,lw=lw,transform=fig.transFigure,**style))
    def rect(left,top,width,height,bg):
        fig.add_artist(Rectangle((left/W,1-(top+height)/H),width/W,height/H,facecolor=bg,edgecolor='none',zorder=.1,transform=fig.transFigure))
    txt(4,10,'Three alternatives' if k==3 else 'Four alternatives',10,ha='left',weight='bold')
    for x,lab,ser in [(146,'Human','human'),(230,'Two-stage R10','two_stage')]:
        ln(x,10,x+21,10,SERIES[ser],1.15,linestyle=(0,(3.6,2.3)) if ser=='two_stage' else '-')
        txt(x+25,10,lab,8.6,col=BLACK,ha='left')
    txt(W-5,10,'Mean ± SEM',8.2,col=GRAY,ha='right')
    ln(4,20,W-4,20,color='#9EB2C0',lw=.68)
    head=47;bottom=36;stride=(H-head-bottom)/k
    ah=stride-30
    aw=132.7;starts=[36.3,195.7,354.8]
    panels=[]
    for j,x in enumerate(starts):
        txt(x-12,33,'ABC'[j],10.5,weight='bold')
        txt(x+aw/2,33,labels[j],9,weight='bold')
    for i,cat in enumerate(cats):
        y=head+i*stride
        txt(8,y+ah/2,cat.title(),9.7,weight='bold',angle=90)
        for j,m in enumerate(METRICS):
            x=starts[j];v=df[(df.task==t)&(df.category==cat)&(df.metric==m)].sort_values('noise_pct')
            assert v.noise_pct.tolist()==X
            ax=fig.add_axes([x/W,1-(y+ah)/H,aw/W,ah/H])
            ax.set_gid('plot-'+cat+'-'+str(j))
            l,h,ticks=limits(v,j)
            ax.set_xlim(65,95);ax.set_ylim(l,h)
            ax.set_xticks(X); ax.set_yticks(ticks)
            ax.tick_params(axis='both',color=AX,labelcolor=SLATE,pad=2.6,direction='out',width=.62)
            ax.spines[['right','top']].set_visible(False)
            for sp in ['left','bottom']:ax.spines[sp].set_color(AX)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#DAE3E9',lw=.43)
            for a,(ser,color) in enumerate(SERIES.items()):
                values=v[ser].values;sem=v[ser+'_sem'].values
                key=ser+'-'+cat+'-'+str(j)
                style=(0,(3.6,2.3)) if ser=='two_stage' else '-'
                line,=ax.plot(xs,values,color=color,lw=[1.03,1.15,1.12][a],ls=style,zorder=3+a)
                line.set_gid('trace-'+key)
                # Only SEM bars are horizontally separated from the nominal x coordinates.
                offset={'human':0,'two_stage':.54}[ser]
                err=ax.errorbar(xs+offset,values,yerr=sem,fmt='none',elinewidth=.8,ecolor=color,
                         capsize=1.5,capthick=.8,zorder=6+a,alpha=.98)
                for q,art in enumerate([*err.lines[1],*err.lines[2]]):
                    art.set_gid('sem-'+key+'-'+str(q))
            panels.append(dict(category=cat,metric=m,lo=l,hi=h,left=x,top=y,width=aw,height=ah,ticks=ticks.tolist()))
    txt((starts[0]+starts[-1]+aw)/2,H-33.5,'Noise level (%)',9)
    ln(4,H-24,W-4,H-24)
    txt(4,H-15,'Independent simulation seeds on the original images. Human and model means use the same task and noise levels.',7.6,GRAY,ha='left')
    txt(4,H-5,'SEM across 20 participants or 10 repeats. Only model error bars are offset horizontally. Vertical scales vary by panel.',7.6,GRAY,ha='left')
    meta[t]=dict(width_mm=173.8,height_mm=hmm,width_pt=W,height_pt=H,panels=panels)
    fig.savefig(HERE/f'{name}.svg',format='svg',metadata={'Date':None,'Title':t+' human and two-stage R10 responses by category'})
    return fig
if __name__=='__main__':
    with PdfPages(HERE/'independent_R10.pdf',metadata={'Title':'R10 | Human and two-stage fit by category and noise level'}) as pdf:
        for k in [3,4]:
            f=draw(k);pdf.savefig(f);plt.close(f)
    (HERE/'layout.json').write_text(json.dumps(meta,indent=1)+'\n',encoding='utf8')
