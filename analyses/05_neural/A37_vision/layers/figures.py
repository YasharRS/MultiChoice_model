from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import pymupdf as pdf
D=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.edgecolor':'#728695','xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.5,'ytick.major.size':2.5,'text.color':'#16354a','axes.labelcolor':'#29465a','xtick.color':'#375268','ytick.color':'#375268','pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.1})
colors=['#14679f','#008575','#b65a28']
grid=pd.read_csv(D/'integrated_35.csv')
levels=pd.read_csv(D/'levels.csv')
noise=[68,74,80,86,92]
def head(fig,number,title,desc):
    fig.text(.054,.956,title,fontsize=11,weight='bold')
    fig.text(.947,.956,'R10   /   '+str(number).zfill(2),fontsize=9,color=colors[1],weight='bold',ha='right')
    fig.text(.054,.92,desc,fontsize=8.5)
def save(book,fig,name):
    book.savefig(fig)
    fig.savefig(D/(name+'.svg'))
    fig.savefig(D/(name+'.png'),dpi=650)
    plt.close(fig)
def lines(book,decode=False):
    fig,axes=plt.subplots(3,2,figsize=(173.8/25.4,181/25.4))
    fig.subplots_adjust(left=.14,right=.96,top=.798,bottom=.161,hspace=.37,wspace=.31)
    if decode:
        head(fig,3,'Category information across unseen object identities','Only the nearest-centroid probe held out objects. The R10 weights stayed fixed throughout.')
        names=['Total activity','Channel activity','Normalized profile']
    else:
        head(fig,1,'Visual responses across five noise levels','Each point averages 36 test images per category, then weights categories equally.')
        names=['Conv1','Conv2','Conv3']
    for j,(task,k) in enumerate([('3class',3),('4class',4)]):
        q=levels[levels.task==task]
        for r in range(3):
            ax=axes[r,j]
            ax.text(-.18,1.025,'ABCDEF'[2*r+j],fontsize=10.5,weight='bold',transform=ax.transAxes)
            if not r:ax.set_title(f'{k}-class model',weight='bold',pad=6)
            ax.grid(axis='y',color='#dce5e9',linewidth=.5)
            ax.set_axisbelow(True)
            for h in range(3):
                col=(f'L{r+1}_'+['rate','channels','shape'][h]+'_cv_pct') if decode else (f'L{h+1}_'+['active_pct','early_pct','onset'][r])
                ax.plot(noise,q[col],color=colors[h],marker=['o','s','^'][h],ms=3.2,label=names[h])
            ax.set_xticks(noise)
            if decode:
                ax.axhline(100/k,color='#6b8290',ls='--',lw=.7)
                ax.set_ylim(10,100)
                ax.set_yticks([20,40,60,80,100])
            elif r!=2:ax.set_ylim(-3,100)
            else:ax.set_ylim(0,22)
            if j==0:ax.set_ylabel(f'Conv{r+1} accuracy (%)' if decode else ['Active sites (%)','Active by bin 5 (%)','Mean first bin'][r])
            if r==2:ax.set_xlabel('Foreground replacement (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
    lines=['Five object-grouped folds per category, repeated 20 times at each noise level. Dashed lines mark chance.',
           'The probe uses spatially pooled counts. Its accuracy does not measure the fitted Wang decisions.'] if decode else [
           'First-bin means include responding sites only. Bin numbers indicate order, not milliseconds.',
           'Conv1 and Conv2 use CPU reconstructions. Conv3 uses the archived R10 first spikes.']
    for y,text in zip([.058,.027],lines):fig.text(.054,y,text)
    save(book,fig,'03_decoding' if decode else '01_layers')
def cells(book):
    fig=plt.figure(figsize=(173.8/25.4,209/25.4))
    head(fig,2,'Activity and behavior in all 35 conditions','Each row represents the same 36 images across all columns. Cell values are percentages.')
    x=grid.sort_values(['task','category','replacement_pct'])
    spec=[('L1_active_pct','Conv1'),('L2_active_pct','Conv2'),('L3_active_pct','Conv3'),('accuracy_pct_wang','Wang'),('accuracy_pct_human','Human')]
    cmap=LinearSegmentedColormap.from_list('grid',['#f1f6f7','#99d4ca','#298889','#173e60'])
    for j,(key,title) in enumerate(spec):
        ax=fig.add_axes([.286+j*.136,.087,.131,.767])
        vals=x[key].to_numpy()
        lim=6 if j==0 else 100
        if j==0:lim=max(6,np.ceil(vals.max()))
        ax.pcolormesh([-.5,.5],np.arange(36)-.5,vals[:,None],cmap=cmap,vmin=0,vmax=lim)
        ax.set_ylim(34.5,-.5)
        ax.axis('off')
        ax.text(.5,1.017,title,ha='center',transform=ax.transAxes,weight='bold',size=9)
        for i,v in enumerate(vals):
            ax.text(0,i,f'{v:.2f}' if not j else f'{v:.1f}',color='white' if v/lim>.59 else '#142f40',ha='center',va='center',size=8)
            if j==0:
                rec=x.iloc[i]
                ax.text(-.63,i,str(rec.replacement_pct)+'%',ha='right',va='center',clip_on=False)
                if i%5==2:ax.text(-2.27,i,rec.task[0]+'   '+rec.category.capitalize(),ha='left',va='center',clip_on=False,weight='bold')
        for y in range(5,35,5):ax.axhline(y-.5,color='white',lw=1.7)
        if not j:firstmax=lim
    fig.text(.056,.886,'Task / class',weight='bold')
    fig.text(.222,.886,'Noise',weight='bold')
    fig.text(.47,.887,'Active sites by bin 30',weight='bold',ha='center',color=colors[1])
    fig.text(.828,.887,'Correct decisions',weight='bold',ha='center',color=colors[1])
    fig.text(.054,.05,f'Shading spans 0 to {firstmax:.0f}% for Conv1 and 0 to 100% elsewhere. Darker cells indicate higher values.')
    fig.text(.054,.024,'Wang accuracy includes timeouts in the denominator. Human accuracy uses the A36 screened trials.')
    save(book,fig,'02_conditions')
with PdfPages(D/'R10_layers.pdf') as book:
    lines(book)
    cells(book)
    lines(book,True)
with pdf.open(D/'R10_layers.pdf') as doc:
    for i,p in enumerate(doc):
        assert all('Arial' in z[3] and doc.extract_font(z[0])[3] for z in p.get_fonts())
        assert all(w[0]>0 and w[2]<p.rect.width for w in p.get_text('words'))
        p.get_pixmap(dpi=118).save(D/f'page{i+1}.png')
