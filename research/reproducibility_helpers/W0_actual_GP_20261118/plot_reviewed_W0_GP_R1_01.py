"""Show the actual measured GP trial and its failed choice guards; no fitting."""
import hashlib,json,math,os,statistics,sys
from pathlib import Path
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
OUT=BASE/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.path.insert(0,str(REPO))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tools.plot_filtered_intrinsic_r3 import human_cells
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def read(p):return json.loads(Path(p).read_bytes())
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def main():
    reviewpath=IND/'actual_W0_post_R3_GP_R1_review_01.json';assert pin(reviewpath)['sha256']=='4bb9813d8489ea2f9d9acb72ac069af660b87628125fba2408690a48edd5d9dd'
    review=read(reviewpath);assert review['status']=='passed' and review['failed_guards']==['choice_jsd','max_response_bias']
    bank=checked(review['verified_bank']);lock=checked(bank['bridge_lock']);target=checked(lock['target']);history=checked(review['history'])
    records=[next(r for r in history['records'] if r['repeat_ids']==[0] and not any(r['coordinates'])),history['records'][-1]]
    scores=[checked(r['score']) for r in records]
    output=OUT/'W0_GP_R1_figures_01';assert not output.exists()
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        human,delta=human_cells(target,{})
        for score,independent in zip(scores,review['records']):
            assert score['repeats']==[0] and score['complete_coverage'] and score['native_paths']==720
            assert abs(score['objective']['J']-independent['J'])<1e-12
            for key,v in independent['metrics'].items():assert abs(score['metrics'][key]-v)<1e-12
        output.mkdir();x=np.array(target['noise_levels'])*100
        for pooled in (True,False):
            fig,axes=plt.subplots(1 if pooled else 4,2,figsize=(12,4.9) if pooled else (12,12.3),squeeze=False)
            for row,label in enumerate([None] if pooled else range(4)):
                for col,endpoint in enumerate(('accuracy','DT')):
                    ax=axes[row,col];means=[];errors=[];factor=100 if endpoint=='accuracy' else 1
                    for noise in target['noise_levels']:
                        cells=[c for c in human if c['noise_level']==noise and (label is None or c['label']==label)]
                        draws=[statistics.fmean(v) for v in zip(*(c[endpoint]['person_means'] for c in cells),strict=True)]
                        means.append(statistics.fmean(c[endpoint]['mean'] for c in cells));errors.append(statistics.stdev(draws)/math.sqrt(20))
                    ax.errorbar(x,np.array(means)*factor,yerr=np.array(errors)*factor,label='Human mean +/- SEM (20 people)',color='#1c2b3b',marker='o',lw=2,capsize=3)
                    for score,name,color,linestyle in zip(scores,('Fixed W0 reference','Actual GP trial: failed choice guards'),('#8a95a4','#008f9a'),('--','-')):
                        y=[statistics.fmean(c['model_accuracy'] if endpoint=='accuracy' else c['model']['DT'] for c in score['conditions'] if c['noise_level']==noise and (label is None or c['label']==label))*factor for noise in target['noise_levels']]
                        ax.plot(x,y,label=name,color=color,marker='s',lw=1.8,ls=linestyle,ms=5)
                    if endpoint=='accuracy':ax.axhline(25,color='#abb3bf',ls=':',lw=1);ax.set_ylim(0,100);ax.set_ylabel('Correct responses (%)')
                    else:ax.set_ylim(0,1.0);ax.set_ylabel('Mean DT (s)')
                    ax.set_title(('Equal-class pooled' if label is None else target['classes'][label].title())+' | '+('Choice accuracy' if endpoint=='accuracy' else 'Decision time'))
                    ax.set_xticks(x);ax.set_xlabel('Gray-pixel noise (%)');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
            handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False,fontsize=9)
            fig.suptitle('4-choice task | measured raw Wang GP trial (R1)',fontsize=17,weight='bold',y=.995)
            fig.text(.08,.024,'All 720 images; paired seed/slots. Human bars: between-person SEM. Native R1 has no repeat SEM.\nDT = neural latency + fixed 404.84 ms. Ties/timeouts remain accuracy errors; DT uses unique decisions.\nJ fell 10.05%, but response-distribution error and bias worsened. Same-cohort reconstruction; not an accepted fit.',fontsize=9,color='#53606d')
            fig.subplots_adjust(top=.80 if pooled else .88,bottom=.24 if pooled else .11,hspace=.47,wspace=.25)
            fig.savefig(output/f'W0_GP_R1_{"pooled" if pooled else "by_class"}.png',dpi=170,facecolor='white');plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,5.2));image=None
        for ax,score,name in zip(axes,scores,('Fixed W0 reference','Actual GP trial')):
            a=np.array([[statistics.fmean(c['model_response'][j]-c['human_response'][j] for c in score['conditions'] if c['label']==label)*100 for j in range(6)] for label in range(4)])
            image=ax.imshow(a,cmap='RdBu_r',vmin=-20,vmax=20,aspect='auto')
            ax.set_xticks(range(6),[c.title() for c in target['classes']]+['Tie','Omit'],rotation=35,ha='right');ax.set_yticks(range(4),[c.title() for c in target['classes']]);ax.set_xlabel('Native response');ax.set_ylabel('True stimulus');ax.set_title(name)
            for i in range(4):
                for j in range(6):ax.text(j,i,f'{a[i,j]:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(a[i,j])>13 else '#192430')
        fig.suptitle('Response mismatch: native minus human (percentage points)',fontsize=15,weight='bold');fig.subplots_adjust(top=.84,bottom=.25,right=.88,wspace=.3)
        bar=fig.add_axes([.91,.25,.018,.59]);fig.colorbar(image,cax=bar,label='Excess (+) or deficit (-), pp')
        fig.text(.08,.035,'Equal-noise means within each stimulus class. Positive Cow-column residuals increased.\nNo probabilistic choice decoder, parameter refit or retrospective model selection was applied.',fontsize=9,color='#53606d');fig.savefig(output/'W0_GP_R1_choice_residuals.png',dpi=170,facecolor='white');plt.close(fig)
        manifest=dict(schema='reviewed_actual_W0_GP_R1_figures_v1',independent_review=pin(reviewpath),source=pin(__file__),bank=review['verified_bank'],history=review['history'],all720_images=True,native_repeats=1,neural_SEM_available=False,human_people=20,human_mean_max_reconstruction_error=delta,confidence_used=False,new_fit=False,accepted=False,files=[pin(p) for p in output.glob('*.png')])
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(output),figures=len(manifest['files']),new_fit=False,accepted=False)))
if __name__=='__main__':main()
