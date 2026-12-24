from predict import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import pymupdf as pdf
schemes=pd.read_csv(OUT/'sensitivity.csv')
tbl=pd.read_csv(OUT/'by_condition.csv')
summary=schemes[schemes.run=='main']
ink='#173752';teal='#006f68';rust='#ad4927';grey='#425f73'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#778a9c','xtick.labelsize':8,'ytick.labelsize':8,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'pdf.fonttype':42,'svg.fonttype':'none'})
names=['Accuracy','Movement onset','Confidence']
stages=['Conv1','Conv2','Conv3','Wang input','Wang activity']
def header(f,title,line,no):
    f.text(.045,.95,title,weight='bold',size=11)
    f.text(.96,.95,f'R10    /    {no:02}',ha='right',size=9,weight='bold',color=teal)
    f.text(.045,.91,line,size=8.25,color=grey)
def save(f,book,name):
    book.savefig(f)
    f.savefig(OUT/(name+'.svg'))
    f.savefig(OUT/(name+'.png'),dpi=550)
    plt.close(f)
def forest(book):
    f,axes=plt.subplots(2,3,figsize=(173.8/25.4,147/25.4))
    f.subplots_adjust(left=.183,right=.959,bottom=.203,top=.77,wspace=.23,hspace=.52)
    header(f,'What does each stage add to predictions of human behavior?',
        'Each point compares the full prediction with one stage removed. Positive values favor retaining that stage.',1)
    for row in range(2):
        f.text(.044,.822-row*.343,f'{3+row}-class model',weight='bold',size=9.5,color=teal)
        for j,ep in enumerate(ENDS):
            ax=axes[row,j]
            part=summary[(summary.task==str(3+row)+'class')&(summary.endpoint==ep)].set_index('block').loc[BLOCKS]
            ax.set_xlim(-2.6,4.6);ax.set_xticks([-2,0,2,4]);ax.set_ylim(4.6,-.55)
            ax.axvline(0,color='#8399a7',lw=.75,ls='--')
            ax.set_yticks(range(5),stages if not j else ['']*5)
            ax.tick_params(axis='y',length=0)
            ax.spines['left'].set_visible(False)
            ax.grid(axis='y',color='#e8eef0',lw=.55)
            ax.set_axisbelow(True)
            for i,(_,r) in enumerate(part.iterrows()):
                clr=teal if r.unique_gain>0 else rust
                ax.plot([r.lo95,r.hi95],[i,i],lw=1,color=clr)
                ax.plot(r.unique_gain,i,'o',ms=4,color=clr)
            ax.set_title(names[j],weight='bold')
    f.text(.565,.117,'Change in squared error (% of baseline error)',ha='center',size=9)
    f.text(.045,.069,'The baseline uses training images from the same category and noise level. All views of the test object stay out.',size=8)
    f.text(.045,.035,'Lines show pointwise 95% object bootstrap intervals for fixed predictions. No correction for multiple comparisons.',size=8)
    save(f,book,'01_contribution')
def matrix(book):
    f=plt.figure(figsize=(173.8/25.4,213/25.4))
    header(f,'Predictive contributions in all 35 conditions','Values show the change in mean squared error after removing a stage, as a percentage of local baseline error.',2)
    cm=LinearSegmentedColormap.from_list('gain',['#a63f27','#efab84','#f8f8f6','#83c9bb','#00695f'],N=256)
    for j,ep in enumerate(ENDS):
        ax=f.add_axes([.186+.261*j,.123,.251,.717])
        z=tbl[tbl.endpoint==ep].sort_values(['task','category','replacement_pct'])
        a=z[['gain_'+s for s in BLOCKS]].to_numpy()
        ax.pcolormesh(np.arange(6)-.5,np.arange(36)-.5,a,cmap=cm,vmin=-6,vmax=6,edgecolor='white',linewidth=.25)
        ax.set_ylim(34.5,-.5);ax.axis('off')
        ax.text(.5,1.056,names[j],ha='center',weight='bold',size=9,transform=ax.transAxes)
        for col,lab in enumerate(['C1','C2','C3','In','W']):
            ax.text(col,-1.26,lab,ha='center',va='center',weight='bold')
        for i,r in enumerate(z.itertuples()):
            if j==0:
                if i%5==2:ax.text(-3.36,i,r.task[0]+'  '+r.category.title(),weight='bold',va='center')
                ax.text(-.72,i,f'{r.replacement_pct}%',ha='right',va='center')
            for col,v in enumerate(a[i]):
                ax.text(col,i,format(v if abs(v)>=.05 else 0,'.1f'),ha='center',va='center',color='white' if abs(v)>4.45 else '#122d40')
        for y in range(5,35,5):ax.axhline(y-.5,color='white',lw=1.65)
    f.text(.043,.853,'Task',weight='bold')
    f.text(.128,.853,'Noise',weight='bold')
    f.text(.045,.088,'C1–C3   Convolutional layers       In   Sensory input to Wang       W   Selective Wang activity',size=8.4)
    f.text(.045,.057,'Teal indicates improvement. Orange indicates worse prediction. Color saturates at ±6. Numbers show actual values.')
    f.text(.045,.028,'Each cell includes 36 images for accuracy and movement onset, and 8–36 eligible images for confidence.')
    save(f,book,'02_conditions')
with PdfPages(OUT/'R10_contributions.pdf') as book:
    forest(book)
    matrix(book)
with pdf.open(OUT/'R10_contributions.pdf') as doc:
    for i,p in enumerate(doc):
        assert not p.get_images() and all('Arial' in z[3] and doc.extract_font(z[0])[3] for z in p.get_fonts())
        p.get_pixmap(dpi=144).save(OUT/f'page{i+1}.png')
        print(i, min(x[0] for x in p.get_text('words')),max(x[2] for x in p.get_text('words')))
